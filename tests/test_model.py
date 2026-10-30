"""Saved artifact: loading, metadata consistency, API vs direct pipeline output."""
import numpy as np
import pandas as pd
import pytest

from src.config import PROCESSED_DIR
from src.features import is_history_feature
from src.predict import load_fallback_artifacts, predict, prepare_input


def test_artifact_loads_and_predicts_probabilities(artifacts):
    pipeline, _ = artifacts
    assert hasattr(pipeline, "predict_proba")
    assert list(pipeline.classes_) == [0, 1]


def test_metadata_matches_pipeline_inputs(artifacts):
    pipeline, metadata = artifacts
    assert list(pipeline.feature_names_in_) == [f["name"] for f in metadata["features"]]
    assert 0 < metadata["threshold"] < 1
    assert metadata["target"]["label_mapping"] == {"0": "no_payment_difficulties",
                                                   "1": "payment_difficulties"}


def test_api_inference_equals_direct_pipeline(client, artifacts, valid_payload):
    pipeline, metadata = artifacts
    X, _ = prepare_input([valid_payload], metadata)
    direct = pipeline.predict_proba(X)[0, 1]
    via_api = client.post("/predict", json=valid_payload).json()["default_probability"]
    assert via_api == pytest.approx(direct, abs=1e-6)


def test_predict_matches_pipeline_on_real_rows(artifacts):
    """Batch of real (unlabelled) application_test rows through both paths."""
    path = PROCESSED_DIR / "features_test.parquet"
    if not path.exists():
        pytest.skip("processed test features not built")
    pipeline, metadata = artifacts
    cols = [f["name"] for f in metadata["features"]]
    sample = pd.read_parquet(path, columns=cols).head(200)
    records = sample.astype(object).where(sample.notna(), None).to_dict("records")
    results = predict(records, strict=False)
    expected = pipeline.predict_proba(prepare_input(records, metadata, strict=False)[0])[:, 1]
    got = np.array([r["default_probability"] for r in results])
    assert np.allclose(got, expected, atol=1e-6)
    assert ((got >= 0) & (got <= 1)).all()


def test_batch_scoring_keeps_compact_model_without_history(artifacts):
    """Library/batch mode never routes to the fallback and adds no serving fields."""
    pipeline, metadata = artifacts
    record = {f["name"]: f["example"] for f in metadata["features"] if not is_history_feature(f["name"])}
    result = predict([record], strict=False)[0]
    expected = pipeline.predict_proba(prepare_input([record], metadata, strict=False)[0])[0, 1]
    assert result["default_probability"] == pytest.approx(expected, abs=1e-6)
    assert "model_name" not in result and "reliability" not in result and result["warnings"] == []


def test_fallback_metadata_matches_its_pipeline():
    fallback = load_fallback_artifacts()
    if fallback is None:
        pytest.skip("application-only fallback not trained")
    pipeline, metadata = fallback
    assert list(pipeline.feature_names_in_) == [f["name"] for f in metadata["features"]]
    assert not any(is_history_feature(f["name"]) for f in metadata["features"])
    assert set(metadata["reliability_levels"]) == {"standard", "reduced", "low"}


def test_prepare_input_rejects_missing_required(metadata):
    required = [f["name"] for f in metadata["features"] if f["required"]]
    if not required:
        pytest.skip("model has no required fields")
    record = {f["name"]: f["example"] for f in metadata["features"]}
    del record[required[0]]
    with pytest.raises(ValueError, match=required[0]):
        prepare_input([record], metadata)
