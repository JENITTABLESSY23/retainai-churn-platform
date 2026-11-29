"""
Unit and integration tests for Persistent Prediction History feature.
Tests database operations, API integration (/history, DELETE /history),
filters, pagination, and failure isolation using an isolated temporary SQLite database.
"""
import pytest
from fastapi.testclient import TestClient

import database
from api import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    """Ensure every test runs with a fresh, isolated temporary SQLite database."""
    test_db_file = tmp_path / "test_history.db"
    monkeypatch.setattr(database, "DEFAULT_DB_PATH", test_db_file)
    monkeypatch.setenv("DB_PATH", str(test_db_file))
    database.init_db(str(test_db_file))
    yield test_db_file


def test_db_init(isolated_db):
    assert isolated_db.exists()
    hist = database.get_history(db_path=str(isolated_db))
    assert hist["total_count"] == 0
    assert hist["records"] == []


def test_insert_single_prediction(isolated_db):
    row_id = database.insert_prediction(
        prediction_type="single",
        customer_id="TEST-001",
        tenure_months=12,
        monthly_charges_usd=70.0,
        churn_probability=0.2641,
        prediction=0,
        predicted_class="Unlikely to Churn",
        model_version="toy-churn-1",
        db_path=str(isolated_db)
    )
    assert row_id == 1
    
    hist = database.get_history(db_path=str(isolated_db))
    assert hist["total_count"] == 1
    assert hist["low_risk_count"] == 1
    assert hist["high_risk_count"] == 0
    assert hist["records"][0]["customer_id"] == "TEST-001"


def test_insert_batch_predictions(isolated_db):
    records = [
        {
            "customer_id": "BATCH-1",
            "tenure_months": 3,
            "monthly_charges_usd": 120.0,
            "churn_probability": 0.5187,
            "prediction": 1,
            "predicted_class": "Likely to Churn",
            "model_version": "toy-churn-1"
        },
        {
            "customer_id": "BATCH-2",
            "tenure_months": 48,
            "monthly_charges_usd": 45.0,
            "churn_probability": 0.0861,
            "prediction": 0,
            "predicted_class": "Unlikely to Churn",
            "model_version": "toy-churn-1"
        }
    ]
    count = database.insert_batch_predictions(records, db_path=str(isolated_db))
    assert count == 2

    hist = database.get_history(db_path=str(isolated_db))
    assert hist["total_count"] == 2
    assert hist["high_risk_count"] == 1
    assert hist["low_risk_count"] == 1
    assert hist["avg_churn_probability"] == round((0.5187 + 0.0861) / 2, 4)


def test_api_predict_persists_to_history(isolated_db):
    payload = {"customer_id": "API-CUST-1", "tenure_months": 24, "monthly_charges_usd": 65.0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200

    resp_h = client.get("/history")
    assert resp_h.status_code == 200
    data = resp_h.json()
    assert data["total_count"] == 1
    assert data["records"][0]["customer_id"] == "API-CUST-1"
    assert data["records"][0]["prediction_type"] == "single"


def test_api_batch_persists_to_history(isolated_db):
    payload = {
        "batch": [
            {"customer_id": "API-B1", "tenure_months": 5, "monthly_charges_usd": 100.0},
            {"customer_id": "API-B2", "tenure_months": 60, "monthly_charges_usd": 30.0}
        ]
    }
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 200

    resp_h = client.get("/history")
    assert resp_h.status_code == 200
    data = resp_h.json()
    assert data["total_count"] == 2
    assert all(r["prediction_type"] == "batch" for r in data["records"])


def test_failed_prediction_not_saved(isolated_db):
    # Invalid request (boolean instead of int)
    payload = {"tenure_months": True, "monthly_charges_usd": 70.0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

    # Check history remains empty
    resp_h = client.get("/history")
    assert resp_h.status_code == 200
    assert resp_h.json()["total_count"] == 0


def test_history_filters(isolated_db):
    # Insert single low risk
    database.insert_prediction("single", "C-LOW", 50, 40.0, 0.1, 0, "Unlikely to Churn", "v1", str(isolated_db))
    # Insert batch high risk
    database.insert_prediction("batch", "C-HIGH", 2, 120.0, 0.8, 1, "Likely to Churn", "v1", str(isolated_db))

    # Filter by prediction_type
    h_single = client.get("/history?prediction_type=single").json()
    assert h_single["total_count"] == 1
    assert h_single["records"][0]["customer_id"] == "C-LOW"

    h_batch = client.get("/history?prediction_type=batch").json()
    assert h_batch["total_count"] == 1
    assert h_batch["records"][0]["customer_id"] == "C-HIGH"

    # Filter by risk_category
    h_high = client.get("/history?risk_category=high").json()
    assert h_high["total_count"] == 1
    assert h_high["records"][0]["customer_id"] == "C-HIGH"

    h_low = client.get("/history?risk_category=low").json()
    assert h_low["total_count"] == 1
    assert h_low["records"][0]["customer_id"] == "C-LOW"

    # Filter by customer_id search
    h_search = client.get("/history?customer_id=HIGH").json()
    assert h_search["total_count"] == 1
    assert h_search["records"][0]["customer_id"] == "C-HIGH"


def test_clear_history_requires_confirmation(isolated_db):
    database.insert_prediction("single", "C1", 10, 50.0, 0.3, 0, "Unlikely to Churn", "v1", str(isolated_db))
    
    # Attempt clear without confirmation -> 400 Bad Request
    resp = client.delete("/history")
    assert resp.status_code == 400
    assert "Confirmation required" in resp.json()["detail"]

    # History is intact
    assert database.get_history(db_path=str(isolated_db))["total_count"] == 1

    # Clear with confirmation -> 200 OK
    resp_ok = client.delete("/history?confirmed=true")
    assert resp_ok.status_code == 200
    assert resp_ok.json()["deleted_records"] == 1

    # Verify history is now empty
    assert database.get_history(db_path=str(isolated_db))["total_count"] == 0
