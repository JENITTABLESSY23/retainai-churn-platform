"""
Integration and validation tests for FastAPI backend (api.py).
Tests REST endpoints, strict Pydantic validation, boundary conditions,
error handling, and model failure simulation using TestClient.
"""
import pytest
from fastapi.testclient import TestClient
from api import app
import engine

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "service" in data
    assert "health" in data
    assert "documentation" in data


def test_health_endpoint_success():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_ready"] is True
    assert "model_version" in data


def test_health_endpoint_model_failure(monkeypatch):
    monkeypatch.setattr(engine, "is_model_ready", lambda: False)
    response = client.get("/health")
    assert response.status_code == 503
    data = response.json()
    assert "detail" in data
    assert "Unhealthy" in data["detail"]


def test_predict_valid_request():
    payload = {"tenure_months": 12, "monthly_charges_usd": 70.0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "churn_probability" in data
    assert "prediction" in data
    assert "predicted_class" in data
    assert "model_version" in data
    assert 0.0 <= data["churn_probability"] <= 1.0
    assert data["prediction"] in (0, 1)
    assert data["predicted_class"] in ("Likely to Churn", "Unlikely to Churn")


def test_predict_boundary_minimum():
    payload = {"tenure_months": 0, "monthly_charges_usd": 0.0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert 0.0 <= data["churn_probability"] <= 1.0


def test_predict_boundary_maximum():
    payload = {"tenure_months": 120, "monthly_charges_usd": 500.0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert 0.0 <= data["churn_probability"] <= 1.0


def test_predict_missing_tenure():
    payload = {"monthly_charges_usd": 70.0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert "errors" in response.json()


def test_predict_missing_monthly_charges():
    payload = {"tenure_months": 12}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert "errors" in response.json()


def test_predict_extra_unexpected_fields():
    # Extra field forbidden by model_config(extra='forbid')
    payload = {"tenure_months": 12, "monthly_charges_usd": 70.0, "extra_coupon": "SAVE20"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    assert "errors" in response.json()


def test_predict_string_as_int():
    payload = {"tenure_months": "twelve", "monthly_charges_usd": 70.0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_string_as_float():
    payload = {"tenure_months": 12, "monthly_charges_usd": "expensive"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_boolean_as_int():
    # Strict validation must reject booleans
    payload = {"tenure_months": True, "monthly_charges_usd": 70.0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_boolean_as_float():
    payload = {"tenure_months": 12, "monthly_charges_usd": False}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_negative_tenure():
    payload = {"tenure_months": -1, "monthly_charges_usd": 70.0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_tenure_above_max():
    payload = {"tenure_months": 121, "monthly_charges_usd": 70.0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_negative_charges():
    payload = {"tenure_months": 12, "monthly_charges_usd": -5.0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_charges_above_max():
    payload = {"tenure_months": 12, "monthly_charges_usd": 500.5}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_nan_rejected():
    raw_json = '{"tenure_months": 12, "monthly_charges_usd": NaN}'
    response = client.post("/predict", content=raw_json, headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_predict_infinity_rejected():
    raw_json = '{"tenure_months": 12, "monthly_charges_usd": Infinity}'
    response = client.post("/predict", content=raw_json, headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_predict_malformed_json():
    response = client.post("/predict", content="invalid{json:", headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_predict_empty_payload():
    response = client.post("/predict", json={})
    assert response.status_code == 422
