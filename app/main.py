"""FastAPI service for the compact Home Credit default-risk model.

Run locally:   uvicorn app.main:app --reload
Swagger UI:    http://127.0.0.1:8000/docs

The request schema is generated from models/metadata.json, i.e. from the exact
feature list the saved pipeline was trained on, so the two can never drift apart.
"""
from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, create_model

from src.config import DAYS_EMPLOYED_SENTINEL, METADATA_PATH
from src.predict import load_artifacts, load_fallback_artifacts, predict

# Log only request counts and latency - never applicant data.
logger = logging.getLogger("home_credit_api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

DISCLAIMER = ("This is a statistical estimate of the probability of payment difficulties, "
              "built for learning purposes. It is not a lending decision and must not be "
              "used as the sole basis for approving or rejecting credit.")
API_VERSION = "1.0.0"


# --------------------------------------------------------------------------- #
# Request schema derived from the model metadata
# --------------------------------------------------------------------------- #
def _numeric_bounds(name: str) -> dict:
    """Sanity bounds per column family (reject clearly impossible values)."""
    if name.startswith("EXT_SOURCE_"):
        return {"ge": 0.0, "le": 1.0}
    if name == "AMT_INCOME_TOTAL":
        return {"gt": 0.0}
    if name.startswith("AMT_") or name.startswith("CNT_"):
        return {"ge": 0.0}
    if name == "DAYS_EMPLOYED":   # <= 0, or the 365243 "not employed" code
        return {"le": float(DAYS_EMPLOYED_SENTINEL)}
    if name.startswith("DAYS_"):  # days relative to the application -> not in the future
        return {"le": 0.0}
    return {}


def build_request_model(features: list[dict]) -> type[BaseModel]:
    fields = {}
    for f in features:
        description = f["description"]
        if f["type"] == "categorical":
            description += f" | known values: {', '.join(f['categories'])}"
            annotation, extra = str, {"min_length": 1, "max_length": 100}
        else:
            annotation, extra = float, _numeric_bounds(f["name"])
        default = ... if f["required"] else None
        if not f["required"]:
            annotation = Optional[annotation]
        fields[f["name"]] = (annotation, Field(default, description=description,
                                               examples=[f["example"]], **extra))
    example = {f["name"]: f["example"] for f in features}
    return create_model("ApplicantFeatures",
                        __config__=ConfigDict(extra="forbid",
                                              json_schema_extra={"examples": [example]}),
                        **fields)


def _load_metadata_for_schema() -> list[dict]:
    try:
        return json.loads(METADATA_PATH.read_text())["features"]
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        return []  # app still starts; /health reports the model as unavailable


FEATURES = _load_metadata_for_schema()
ApplicantFeatures = build_request_model(FEATURES)


class PredictionResponse(BaseModel):
    default_probability: float = Field(description="Estimated probability of payment difficulties (TARGET=1)")
    predicted_class: int = Field(description="1 = payment difficulties expected at the model threshold, 0 = not")
    predicted_label: str
    risk_band: Literal["low", "medium", "high"]
    threshold: float
    model_name: str = Field(description="The model that produced this score")
    reliability: Literal["standard", "reduced", "low"] = Field(
        description="standard: history and external scores given; reduced: no history field "
                    "(scored by the application-only fallback); low: no external score given")
    warnings: list[str]
    disclaimer: str


# --------------------------------------------------------------------------- #
# Application
# --------------------------------------------------------------------------- #
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at start-up (never per request)."""
    try:
        _, metadata = load_artifacts()
        app.state.model_loaded, app.state.metadata, app.state.load_error = True, metadata, None
        logger.info("model loaded: %s", metadata["model_name"])
    except Exception as exc:  # noqa: BLE001 - report any loading problem via /health
        app.state.model_loaded, app.state.metadata, app.state.load_error = False, None, str(exc)
        logger.error("model could not be loaded: %s", exc)
    fallback = load_fallback_artifacts()
    app.state.fallback_name = fallback[1]["model_name"] if fallback else None
    if fallback is None:
        logger.warning("application-only fallback not available: requests without history "
                       "will be scored by the compact model")
    app.state.request_count = 0
    yield


app = FastAPI(
    title="Home Credit Default Risk API",
    description="Estimates the probability that a loan applicant will have payment difficulties. "
                + DISCLAIMER,
    version=API_VERSION,
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    """422 with field, message and type only - FastAPI's default response echoes
    the submitted applicant data back in an "input" field, which we avoid."""
    errors = [{"field": ".".join(str(p) for p in err["loc"] if p != "body"),
               "message": err["msg"], "type": err["type"]} for err in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.middleware("http")
async def log_latency(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    request.app.state.request_count = getattr(request.app.state, "request_count", 0) + 1
    logger.info("%s %s -> %s in %.1f ms", request.method, request.url.path,
                response.status_code, (time.perf_counter() - start) * 1000)
    return response


@app.get("/")
def root():
    return {
        "name": "Home Credit Default Risk API",
        "version": API_VERSION,
        "objective": "Estimate the probability of payment difficulties (TARGET=1) for a loan applicant",
        "routing": "requests without any credit-history field are scored by an application-only "
                   "fallback model; every response states its reliability level",
        "endpoints": {"GET /health": "service and model status",
                      "POST /predict": "score one applicant",
                      "GET /docs": "interactive Swagger UI"},
        "disclaimer": DISCLAIMER,
    }


@app.get("/health")
def health(request: Request):
    state = request.app.state
    meta = state.metadata if state.model_loaded else None
    return {
        "status": "ok" if state.model_loaded else "degraded",
        "model_loaded": state.model_loaded,
        "model_name": meta["model_name"] if meta else None,
        "trained_at_utc": meta["trained_at_utc"] if meta else None,
        "n_features": len(meta["features"]) if meta else 0,
        "threshold": meta["threshold"] if meta else None,
        "fallback_model_loaded": state.fallback_name is not None,
        "fallback_model_name": state.fallback_name,
        "error": None if state.model_loaded else "model artifact unavailable",
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_endpoint(applicant: ApplicantFeatures, request: Request):  # type: ignore[valid-type]
    state = request.app.state
    if not state.model_loaded:
        raise HTTPException(status_code=503, detail="Model is not available. Train it with: python -m src.train")
    try:
        result = predict([applicant.model_dump()], serving=True)[0]
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception:  # noqa: BLE001 - don't leak internals or applicant data
        logger.exception("prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed due to an internal error.")
    return {**result, "disclaimer": DISCLAIMER}
