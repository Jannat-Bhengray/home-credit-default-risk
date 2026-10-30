"""Shared pytest fixtures."""
import pytest
from fastapi.testclient import TestClient

from src.config import METADATA_PATH, MODEL_PATH

if not (MODEL_PATH.exists() and METADATA_PATH.exists()):
    pytest.exit("Model artifacts missing - run `python -m src.train` first.", returncode=1)

from app.main import app  # noqa: E402  (import after the artifact check)
from src.predict import load_artifacts  # noqa: E402


@pytest.fixture(scope="session")
def artifacts():
    return load_artifacts()


@pytest.fixture(scope="session")
def metadata(artifacts):
    return artifacts[1]


@pytest.fixture()
def client():
    # The context manager runs the FastAPI lifespan (model loading).
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def valid_payload(metadata):
    """A typical applicant built from training medians / most frequent categories."""
    return {f["name"]: f["example"] for f in metadata["features"]}


@pytest.fixture()
def required_only_payload(metadata):
    return {f["name"]: f["example"] for f in metadata["features"] if f["required"]}
