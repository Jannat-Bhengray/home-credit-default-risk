"""API behaviour: health, valid predictions, validation errors, failure modes."""
import pytest

import src.predict as predict_module
from src.features import is_history_feature
from src.predict import load_fallback_artifacts, predict, prepare_input


@pytest.fixture()
def history_fields(metadata):
    fields = [f["name"] for f in metadata["features"] if is_history_feature(f["name"])]
    if not fields:
        pytest.skip("model has no history features")
    return fields


def _history_warnings(body):
    return [w for w in body["warnings"] if w.startswith("credit-history fields not provided")]


def test_root_describes_service(client):
    body = client.get("/").json()
    assert "disclaimer" in body and "POST /predict" in body["endpoints"]


def test_health_reports_loaded_model(client, metadata):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["n_features"] == len(metadata["features"])
    assert 0 < body["threshold"] < 1


def test_valid_prediction_structure_and_types(client, valid_payload):
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 200, response.text
    body = response.json()
    assert isinstance(body["default_probability"], float)
    assert 0.0 <= body["default_probability"] <= 1.0
    assert body["predicted_class"] in (0, 1)
    assert body["risk_band"] in ("low", "medium", "high")
    assert body["predicted_class"] == int(body["default_probability"] >= body["threshold"])
    assert isinstance(body["warnings"], list) and isinstance(body["disclaimer"], str)


def test_optional_history_fields_can_be_omitted(client, required_only_payload):
    response = client.post("/predict", json=required_only_payload)
    assert response.status_code == 200, response.text


def test_missing_required_field_returns_422(client, valid_payload, metadata):
    required = [f["name"] for f in metadata["features"] if f["required"]]
    if not required:
        pytest.skip("model has no required fields")
    del valid_payload[required[0]]
    assert client.post("/predict", json=valid_payload).status_code == 422


def test_wrong_type_returns_422(client, valid_payload, metadata):
    numeric = next(f["name"] for f in metadata["features"] if f["type"] == "numeric")
    valid_payload[numeric] = "not-a-number"
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 422
    assert response.json()["detail"][0]["field"] == numeric


def test_validation_error_does_not_echo_applicant_data(client, valid_payload):
    valid_payload["EXT_SOURCE_2"] = 1.5 if "EXT_SOURCE_2" in valid_payload else "bad"
    body = client.post("/predict", json=valid_payload).text
    assert "input" not in body
    assert str(valid_payload.get("AMT_CREDIT", "513000")) not in body


def test_out_of_range_value_returns_422(client, valid_payload):
    ext = next((k for k in valid_payload if k.startswith("EXT_SOURCE_")), None)
    if ext is None:
        pytest.skip("no EXT_SOURCE feature in this model")
    valid_payload[ext] = 1.5  # external scores are normalised to [0, 1]
    assert client.post("/predict", json=valid_payload).status_code == 422


def test_unknown_field_is_rejected(client, valid_payload):
    valid_payload["NOT_A_FEATURE"] = 1
    assert client.post("/predict", json=valid_payload).status_code == 422


def test_empty_body_returns_422(client, metadata):
    if not any(f["required"] for f in metadata["features"]):
        pytest.skip("model has no required fields")
    assert client.post("/predict", json={}).status_code == 422


def test_unseen_category_is_handled_with_warning(client, valid_payload, metadata):
    cat = next((f["name"] for f in metadata["features"] if f["type"] == "categorical"), None)
    if cat is None:
        pytest.skip("no categorical feature in this model")
    valid_payload[cat] = "A brand new category"
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 200
    assert any(cat in w for w in response.json()["warnings"])


@pytest.fixture()
def fallback():
    artifacts = load_fallback_artifacts()
    if artifacts is None:
        pytest.skip("application-only fallback not trained")
    return artifacts


def test_complete_history_gives_no_history_warning(client, valid_payload, history_fields, metadata):
    body = client.post("/predict", json=valid_payload).json()
    assert body["warnings"] == []
    assert body["reliability"] == "standard" and body["model_name"] == metadata["model_name"]


def test_partially_missing_history_names_exactly_the_missing_fields(client, valid_payload, history_fields):
    omitted = history_fields[:3]
    for name in omitted:
        del valid_payload[name]
    valid_payload[history_fields[3]] = None  # explicit null counts as not provided
    omitted.append(history_fields[3])
    body = client.post("/predict", json=valid_payload).json()
    warnings = _history_warnings(body)
    assert len(warnings) == 1
    assert f"({len(omitted)} of {len(history_fields)})" in warnings[0]
    listed = warnings[0].split(": ", 1)[1].split(". ", 1)[0].split(", ")
    assert listed == omitted
    assert body["reliability"] == "standard"


def test_history_warning_does_not_change_prediction(client, valid_payload, history_fields):
    payload = {k: v for k, v in valid_payload.items() if k not in history_fields[:5]}
    body = client.post("/predict", json=payload).json()
    expected = predict([payload])[0]  # library default: compact model, no extra warnings
    for key in ("default_probability", "predicted_class", "predicted_label", "risk_band", "threshold"):
        assert body[key] == expected[key]
    assert expected["warnings"] == []
    assert set(body) == {"default_probability", "predicted_class", "predicted_label", "risk_band",
                         "threshold", "model_name", "reliability", "warnings", "disclaimer"}


def test_no_history_is_scored_by_fallback_model(client, valid_payload, history_fields, fallback):
    pipeline, meta = fallback
    payload = {k: v for k, v in valid_payload.items() if k not in history_fields}
    body = client.post("/predict", json=payload).json()
    X, _ = prepare_input([payload], meta)
    assert body["default_probability"] == pytest.approx(pipeline.predict_proba(X)[0, 1], abs=1e-6)
    assert body["model_name"] == meta["model_name"]
    assert body["threshold"] == pytest.approx(meta["threshold"], abs=1e-6)
    assert body["reliability"] == "reduced"
    assert _history_warnings(body) == []  # the compact model's "scored as no record" note no longer applies
    assert any("application-only fallback" in w and str(meta["reliability_levels"]["reduced"]["test_roc_auc"]) in w
               for w in body["warnings"])


def test_no_external_score_is_flagged_low(client, valid_payload, required_only_payload, metadata, fallback):
    ext = [f["name"] for f in metadata["features"] if f["name"].startswith("EXT_SOURCE_")]
    with_history = {k: v for k, v in valid_payload.items() if k not in ext}
    body = client.post("/predict", json=with_history).json()
    assert body["reliability"] == "low" and body["model_name"] == metadata["model_name"]
    body = client.post("/predict", json=required_only_payload).json()
    assert body["reliability"] == "low" and body["model_name"] == fallback[1]["model_name"]
    assert any("reliability is low" in w for w in body["warnings"])


def test_without_fallback_no_history_uses_compact_model(client, valid_payload, history_fields, metadata,
                                                        monkeypatch):
    monkeypatch.setattr(predict_module, "load_fallback_artifacts", lambda: None)
    payload = {k: v for k, v in valid_payload.items() if k not in history_fields}
    body = client.post("/predict", json=payload).json()
    assert body["model_name"] == metadata["model_name"] and body["reliability"] == "reduced"
    warnings = _history_warnings(body)
    assert len(warnings) == 1 and f"(all {len(history_fields)})" in warnings[0]


def test_health_reports_fallback(client, fallback):
    body = client.get("/health").json()
    assert body["fallback_model_loaded"] is True
    assert body["fallback_model_name"] == fallback[1]["model_name"]


def test_returns_503_when_model_unavailable(client, valid_payload):
    client.app.state.model_loaded = False
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 503
    assert client.get("/health").json()["model_loaded"] is False
