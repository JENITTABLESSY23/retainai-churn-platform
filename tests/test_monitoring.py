"""
Automated test suite for API Monitoring & Observability (/metrics/summary, /metrics/recent).
Tests metrics recording, latency buffers, exclusion of monitoring routes,
prediction traffic isolation, and failure reporting.
"""
import pytest
from fastapi.testclient import TestClient

from api import app
import monitoring

client = TestClient(app)


@pytest.fixture(autouse=True)
def clean_monitoring_state():
    """Reset in-memory monitoring metrics before and after each test for determinism."""
    monitoring.reset_metrics()
    yield
    monitoring.reset_metrics()


def test_metrics_summary_structure():
    response = client.get("/metrics/summary")
    assert response.status_code == 200
    data = response.json()
    
    assert "application" in data
    assert "uptime_seconds" in data
    assert "model_ready" in data
    assert "model_version" in data
    assert "total_requests" in data
    assert "successful_requests" in data
    assert "failed_requests" in data
    assert "success_rate_pct" in data
    assert "prediction_traffic_requests" in data
    assert "avg_latency_ms" in data
    assert "p95_latency_ms" in data
    assert "status_codes" in data
    assert "endpoint_counts" in data


def test_metrics_endpoints_do_not_self_inflate():
    """Ensure querying /metrics/summary and /metrics/recent does not count as traffic."""
    assert monitoring.get_summary()["total_requests"] == 0
    client.get("/metrics/summary")
    client.get("/metrics/summary")
    client.get("/metrics/recent")
    assert monitoring.get_summary()["total_requests"] == 0


def test_prediction_request_increments_metrics():
    payload = {"tenure_months": 12, "monthly_charges_usd": 70.0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200

    summary = monitoring.get_summary()
    assert summary["total_requests"] == 1
    assert summary["successful_requests"] == 1
    assert summary["failed_requests"] == 0
    assert summary["prediction_traffic_requests"] == 1
    assert summary["status_codes"].get("200") == 1
    assert summary["endpoint_counts"].get("POST /predict") == 1
    assert summary["avg_latency_ms"] >= 0.0


def test_health_check_excluded_from_prediction_traffic():
    """Health requests are monitored for server load but not counted as customer prediction traffic."""
    resp = client.get("/health")
    assert resp.status_code == 200

    summary = monitoring.get_summary()
    assert summary["total_requests"] == 1
    assert summary["prediction_traffic_requests"] == 0
    assert summary["endpoint_counts"].get("GET /health") == 1


def test_failed_requests_tracked_correctly():
    # Trigger 422 Unprocessable Content (boolean input)
    payload = {"tenure_months": True, "monthly_charges_usd": 70.0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

    summary = monitoring.get_summary()
    assert summary["total_requests"] == 1
    assert summary["successful_requests"] == 0
    assert summary["failed_requests"] == 1
    assert summary["status_codes"].get("422") == 1

    recent = monitoring.get_recent()
    assert len(recent["recent_errors"]) == 1
    assert recent["recent_errors"][0]["status_code"] == 422


def test_batch_prediction_traffic_tracked():
    batch_payload = {
        "batch": [
            {"tenure_months": 5, "monthly_charges_usd": 100.0},
            {"tenure_months": 36, "monthly_charges_usd": 40.0}
        ]
    }
    response = client.post("/predict/batch", json=batch_payload)
    assert response.status_code == 200

    summary = monitoring.get_summary()
    assert summary["total_requests"] == 1
    assert summary["prediction_traffic_requests"] == 1
    assert summary["endpoint_counts"].get("POST /predict/batch") == 1


def test_metrics_recent_structure():
    client.post("/predict", json={"tenure_months": 10, "monthly_charges_usd": 50.0})
    response = client.get("/metrics/recent")
    assert response.status_code == 200
    data = response.json()
    assert "recent_requests" in data
    assert "recent_errors" in data
    assert len(data["recent_requests"]) == 1
    req = data["recent_requests"][0]
    assert req["endpoint"] == "/predict"
    assert req["status_code"] == 200
    assert "latency_ms" in req
