"""
Unit tests for inference engine (engine.py).
Tests prediction logic, edge cases, data types, and model metadata.
"""
import math
import pytest
from engine import predict, is_model_ready, get_model_metadata


def test_is_model_ready():
    assert is_model_ready() is True


def test_get_model_metadata():
    meta = get_model_metadata()
    assert "version" in meta
    assert "features" in meta
    assert "threshold" in meta
    assert isinstance(meta["features"], list)


def test_engine_valid_predictions():
    res = predict(12, 70.0)
    assert "churn_probability" in res
    assert "prediction" in res
    assert "predicted_class" in res
    assert "model_version" in res
    assert 0.0 <= res["churn_probability"] <= 1.0
    assert res["prediction"] in (0, 1)
    assert res["predicted_class"] in ("Likely to Churn", "Unlikely to Churn")


def test_engine_boundary_values():
    res_min = predict(0, 0.0)
    assert 0.0 <= res_min["churn_probability"] <= 1.0

    res_max = predict(120, 500.0)
    assert 0.0 <= res_max["churn_probability"] <= 1.0


def test_engine_rejects_booleans():
    with pytest.raises(ValueError, match="non-boolean"):
        predict(True, 50.0)
    with pytest.raises(ValueError, match="non-boolean"):
        predict(10, False)


def test_engine_rejects_non_finite_values():
    with pytest.raises(ValueError, match="finite numbers"):
        predict(10, float("nan"))
    with pytest.raises(ValueError, match="finite numbers"):
        predict(10, float("inf"))
    with pytest.raises(ValueError, match="finite numbers"):
        predict(10, float("-inf"))


def test_engine_rejects_out_of_range():
    with pytest.raises(ValueError, match="outside supported range"):
        predict(-1, 50.0)
    with pytest.raises(ValueError, match="outside supported range"):
        predict(121, 50.0)
    with pytest.raises(ValueError, match="outside supported range"):
        predict(10, -0.1)
    with pytest.raises(ValueError, match="outside supported range"):
        predict(10, 500.1)


def test_engine_rejects_strings():
    with pytest.raises(ValueError, match="finite numbers"):
        predict("12", 50.0)
    with pytest.raises(ValueError, match="finite numbers"):
        predict(12, "50.0")
