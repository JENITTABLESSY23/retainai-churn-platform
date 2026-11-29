"""
Unit and integration tests for Batch Customer Churn Prediction.
Tests POST /predict/batch endpoint, validation logic, consistency,
and CSV parser behavior.
"""
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import app
from ui import validate_and_parse_csv

client = TestClient(app)


def test_batch_valid_request():
    payload = {
        "batch": [
            {"customer_id": "C-101", "tenure_months": 3, "monthly_charges_usd": 120.0},
            {"customer_id": "C-102", "tenure_months": 48, "monthly_charges_usd": 45.0},
            {"customer_id": "C-103", "tenure_months": 12, "monthly_charges_usd": 80.0}
        ]
    }
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["total_processed"] == 3
    assert "model_version" in data
    assert len(data["predictions"]) == 3
    
    first = data["predictions"][0]
    assert first["customer_id"] == "C-101"
    assert first["tenure_months"] == 3
    assert first["monthly_charges_usd"] == 120.0
    assert 0.0 <= first["churn_probability"] <= 1.0
    assert first["prediction"] in (0, 1)
    assert first["predicted_class"] in ("Likely to Churn", "Unlikely to Churn")


def test_batch_prediction_consistency_with_single():
    """Verify single and batch endpoints produce identical predictions for the same inputs."""
    sample = {"tenure_months": 12, "monthly_charges_usd": 70.0}
    
    single_resp = client.post("/predict", json=sample)
    assert single_resp.status_code == 200
    single_data = single_resp.json()

    batch_resp = client.post("/predict/batch", json={"batch": [sample]})
    assert batch_resp.status_code == 200
    batch_item = batch_resp.json()["predictions"][0]

    assert single_data["churn_probability"] == batch_item["churn_probability"]
    assert single_data["prediction"] == batch_item["prediction"]
    assert single_data["predicted_class"] == batch_item["predicted_class"]
    assert single_data["model_version"] == batch_item["model_version"]


def test_batch_auto_generated_customer_id():
    payload = {
        "batch": [
            {"tenure_months": 24, "monthly_charges_usd": 60.0}
        ]
    }
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    assert response.json()["predictions"][0]["customer_id"] == "ROW-1"


def test_batch_empty_rejected():
    payload = {"batch": []}
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 422


def test_batch_missing_fields_rejected():
    payload = {
        "batch": [
            {"tenure_months": 12}  # missing monthly_charges_usd
        ]
    }
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 422


def test_batch_boolean_rejected():
    payload = {
        "batch": [
            {"tenure_months": True, "monthly_charges_usd": 50.0}
        ]
    }
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 422


def test_batch_out_of_range_rejected():
    payload = {
        "batch": [
            {"tenure_months": 150, "monthly_charges_usd": 50.0}
        ]
    }
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 422


def test_batch_non_finite_rejected():
    raw_json = '{"batch": [{"tenure_months": 10, "monthly_charges_usd": NaN}]}'
    response = client.post("/predict/batch", content=raw_json, headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_batch_extra_field_rejected():
    payload = {
        "batch": [
            {"tenure_months": 12, "monthly_charges_usd": 50.0, "extra_coupon": "SAVE"}
        ]
    }
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 422


# --- Tests for CSV Validator in ui.py ---

def test_csv_validator_valid():
    df = pd.DataFrame({
        "customer_id": ["C1", "C2"],
        "tenure_months": [12, 24],
        "monthly_charges_usd": [70.0, 50.0]
    })
    is_valid, records, errors = validate_and_parse_csv(df)
    assert is_valid is True
    assert len(records) == 2
    assert len(errors) == 0
    assert records[0]["customer_id"] == "C1"
    assert records[0]["tenure_months"] == 12


def test_csv_validator_missing_column():
    df = pd.DataFrame({"tenure_months": [12, 24]})
    is_valid, records, errors = validate_and_parse_csv(df)
    assert is_valid is False
    assert any("monthly_charges_usd" in err for err in errors)


def test_csv_validator_empty():
    df = pd.DataFrame()
    is_valid, records, errors = validate_and_parse_csv(df)
    assert is_valid is False
    assert len(errors) > 0


def test_csv_validator_out_of_range_row():
    df = pd.DataFrame({
        "tenure_months": [12, -5, 200],
        "monthly_charges_usd": [70.0, 600.0, 50.0]
    })
    is_valid, records, errors = validate_and_parse_csv(df)
    assert is_valid is False
    assert any("Row 2" in err for err in errors)
    assert any("Row 3" in err for err in errors)


def test_csv_validator_boolean_rejected():
    df = pd.DataFrame({
        "tenure_months": [True],
        "monthly_charges_usd": [50.0]
    })
    is_valid, records, errors = validate_and_parse_csv(df)
    assert is_valid is False
    assert any("boolean" in err.lower() for err in errors)
