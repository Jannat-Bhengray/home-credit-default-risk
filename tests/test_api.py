"""API behaviour: health, valid predictions, validation errors, failure modes."""
import pytest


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


def test_returns_503_when_model_unavailable(client, valid_payload):
    client.app.state.model_loaded = False
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 503
    assert client.get("/health").json()["model_loaded"] is False
