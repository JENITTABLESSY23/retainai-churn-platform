"""
In-memory API Monitoring & Observability Module for RetainAI.
Collects request counts, status distributions, latencies, endpoint breakdown,
and error summaries in bounded deques to prevent memory leaks.
"""
from collections import defaultdict, deque
from datetime import datetime, timezone
import math
import threading
import time
from typing import Any, Dict, List, Optional

START_TIME = datetime.now(timezone.utc)
_lock = threading.Lock()

# Bounded in-memory buffers
_LATENCY_BUFFER_MAX = 200
_RECENT_REQUESTS_MAX = 50
_RECENT_ERRORS_MAX = 20

_total_requests = 0
_successful_requests = 0
_failed_requests = 0
_prediction_requests = 0
_status_codes: Dict[str, int] = defaultdict(int)
_endpoint_counts: Dict[str, int] = defaultdict(int)
_recent_latencies: deque = deque(maxlen=_LATENCY_BUFFER_MAX)
_recent_requests: deque = deque(maxlen=_RECENT_REQUESTS_MAX)
_recent_errors: deque = deque(maxlen=_RECENT_ERRORS_MAX)


def is_excluded_path(path: str) -> bool:
    """Paths that should not be tracked to avoid self-inflating monitoring metrics."""
    normalized = path.rstrip("/").lower()
    return normalized in (
        "/metrics/summary",
        "/metrics/recent",
        "/favicon.ico",
        "/docs",
        "/redoc",
        "/openapi.json"
    )


def is_prediction_path(path: str) -> bool:
    """Paths that constitute actual customer inference traffic."""
    normalized = path.rstrip("/").lower()
    return normalized in ("/predict", "/predict/batch")


def record_request(
    method: str,
    path: str,
    status_code: int,
    latency_ms: float,
    error_detail: Optional[str] = None
) -> None:
    if is_excluded_path(path):
        return

    global _total_requests, _successful_requests, _failed_requests, _prediction_requests

    ts = datetime.now(timezone.utc).isoformat()
    latency_rounded = round(latency_ms, 2)
    endpoint_key = f"{method.upper()} {path}"

    with _lock:
        _total_requests += 1
        _status_codes[str(status_code)] += 1
        _endpoint_counts[endpoint_key] += 1
        _recent_latencies.append(latency_rounded)

        if status_code < 400:
            _successful_requests += 1
        else:
            _failed_requests += 1

        if is_prediction_path(path):
            _prediction_requests += 1

        _recent_requests.append({
            "timestamp": ts,
            "method": method.upper(),
            "endpoint": path,
            "status_code": status_code,
            "latency_ms": latency_rounded
        })

        if status_code >= 400:
            _recent_errors.append({
                "timestamp": ts,
                "method": method.upper(),
                "endpoint": path,
                "status_code": status_code,
                "message": error_detail or f"HTTP {status_code} error"
            })


def get_summary(model_ready: bool = True, model_version: str = "unknown") -> Dict[str, Any]:
    with _lock:
        now = datetime.now(timezone.utc)
        uptime_seconds = int((now - START_TIME).total_seconds())

        latencies = list(_recent_latencies)
        avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0

        p95_latency = 0.0
        if latencies:
            sorted_lat = sorted(latencies)
            p95_idx = min(int(math.ceil(0.95 * len(sorted_lat))) - 1, len(sorted_lat) - 1)
            p95_latency = sorted_lat[max(0, p95_idx)]

        success_rate = (
            round((_successful_requests / _total_requests) * 100.0, 1)
            if _total_requests > 0
            else 100.0
        )

        return {
            "application": "RetainAI Inference Service",
            "uptime_seconds": uptime_seconds,
            "start_time_utc": START_TIME.isoformat(),
            "model_ready": model_ready,
            "model_version": model_version,
            "total_requests": _total_requests,
            "successful_requests": _successful_requests,
            "failed_requests": _failed_requests,
            "success_rate_pct": success_rate,
            "prediction_traffic_requests": _prediction_requests,
            "avg_latency_ms": avg_latency,
            "p95_latency_ms": p95_latency,
            "status_codes": dict(_status_codes),
            "endpoint_counts": dict(_endpoint_counts)
        }


def get_recent() -> Dict[str, Any]:
    with _lock:
        return {
            "recent_requests": list(_recent_requests)[::-1],  # newest first
            "recent_errors": list(_recent_errors)[::-1]
        }


def reset_metrics() -> None:
    """Reset counters and buffers (primarily for deterministic unit testing)."""
    global _total_requests, _successful_requests, _failed_requests, _prediction_requests
    with _lock:
        _total_requests = 0
        _successful_requests = 0
        _failed_requests = 0
        _prediction_requests = 0
        _status_codes.clear()
        _endpoint_counts.clear()
        _recent_latencies.clear()
        _recent_requests.clear()
        _recent_errors.clear()
