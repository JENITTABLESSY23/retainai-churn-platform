"""
FastAPI Backend for End-to-End AI Churn Prediction Service.
Features:
- Strict Pydantic v2 input validation (forbids extra fields, non-finite floats, booleans, out-of-range values).
- Structured logging omitting sensitive customer data.
- Request observability middleware tracking latency, rates, and status distributions.
- In-memory monitoring endpoints (/metrics/summary, /metrics/recent).
- Health / readiness check verifying model availability.
- Single and batch inference routes.
- Persistent SQLite prediction history logging and retrieval.
- Robust exception handling without leaking internal stack traces.
- CORS middleware for frontend and web client connectivity.
"""
import logging
import time
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException, Query, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

import database
import engine
from engine import predict, is_model_ready, get_model_metadata
import monitoring

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("api")

app = FastAPI(
    title="Customer Churn Prediction API",
    description=(
        "Production-ready MLOps API for customer churn probability inference. "
        "Provides strict validation, health readiness probing, batch scoring, "
        "persistent prediction history, and real-time observability metrics."
    ),
    version="1.2.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Observability Middleware ---

@app.middleware("http")
async def monitor_requests_middleware(request: Request, call_next) -> Response:
    start_time = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    except Exception as exc:
        status_code = 500
        monitoring.record_request(
            method=request.method,
            path=request.url.path,
            status_code=500,
            latency_ms=(time.perf_counter() - start_time) * 1000,
            error_detail="Internal server error"
        )
        raise exc
    finally:
        duration_ms = (time.perf_counter() - start_time) * 1000
        monitoring.record_request(
            method=request.method,
            path=request.url.path,
            status_code=status_code,
            latency_ms=duration_ms
        )


# --- Input & Output Schemas ---

class PredictionInput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "customer_id": "CUST-001",
                "tenure_months": 12,
                "monthly_charges_usd": 70.0
            }
        }
    )
    customer_id: Optional[str] = Field(
        default=None,
        description="Optional customer or record identifier."
    )
    tenure_months: int = Field(
        ...,
        strict=True,
        ge=0,
        le=120,
        description="Customer account tenure in months (allowed integer range: 0 to 120)"
    )
    monthly_charges_usd: float = Field(
        ...,
        strict=True,
        ge=0.0,
        le=500.0,
        allow_inf_nan=False,
        description="Customer monthly charges in USD (allowed float range: 0.0 to 500.0, no NaN/inf)"
    )


class PredictionOutput(BaseModel):
    churn_probability: float = Field(..., description="Estimated churn probability between 0.0 and 1.0")
    prediction: int = Field(..., description="Binary churn classification (1 = Churn, 0 = Retain)")
    predicted_class: str = Field(..., description="Human-readable prediction label")
    model_version: str = Field(..., description="Model artifact identifier")


# --- Batch Prediction Schemas ---

class BatchPredictionItem(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "customer_id": "CUST-001",
                "tenure_months": 12,
                "monthly_charges_usd": 70.0
            }
        }
    )
    customer_id: Optional[str] = Field(
        default=None,
        description="Optional customer or record identifier. If omitted, a stable row identifier will be generated."
    )
    tenure_months: int = Field(
        ...,
        strict=True,
        ge=0,
        le=120,
        description="Customer account tenure in months (allowed integer range: 0 to 120)"
    )
    monthly_charges_usd: float = Field(
        ...,
        strict=True,
        ge=0.0,
        le=500.0,
        allow_inf_nan=False,
        description="Customer monthly charges in USD (allowed float range: 0.0 to 500.0, no NaN/inf)"
    )


class BatchPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    batch: List[BatchPredictionItem] = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="List of customer records to evaluate (batch size between 1 and 1000)"
    )


class BatchPredictionItemResponse(BaseModel):
    index: int = Field(..., description="0-based row index in input batch")
    customer_id: str = Field(..., description="Customer ID or generated row identifier")
    tenure_months: int = Field(..., description="Original customer tenure")
    monthly_charges_usd: float = Field(..., description="Original monthly charges")
    churn_probability: float = Field(..., description="Estimated churn probability between 0.0 and 1.0")
    prediction: int = Field(..., description="Binary churn classification (1 = Churn, 0 = Retain)")
    predicted_class: str = Field(..., description="Human-readable prediction label")
    model_version: str = Field(..., description="Model artifact identifier")


class BatchPredictionResponse(BaseModel):
    total_processed: int = Field(..., description="Total records successfully scored")
    model_version: str = Field(..., description="Model artifact identifier")
    predictions: List[BatchPredictionItemResponse] = Field(..., description="List of predictions")


class HealthResponse(BaseModel):
    status: str
    model_ready: bool
    model_version: str
    is_baseline_educational: bool


# --- Exception Handlers ---

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    errors = []
    for err in exc.errors():
        field = ".".join(str(loc) for loc in err.get("loc", []))
        errors.append({
            "field": field,
            "message": err.get("msg", "Invalid input"),
            "type": err.get("type", "value_error")
        })
    logger.warning("Rejected invalid request: %d validation error(s)", len(errors))
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": "Request validation failed", "errors": errors}
    )


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    logger.warning("Business logic validation error: %s", str(exc))
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": str(exc)}
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    logger.error("Unhandled server exception: %s", str(exc))
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An internal server error occurred. Please contact the administrator."}
    )


# --- Core Endpoints ---

@app.get("/", tags=["General"])
def root() -> Dict[str, Any]:
    return {
        "service": "Customer Churn Prediction API",
        "version": "1.2.0",
        "health": "/health",
        "documentation": "/docs",
        "history": "/history",
        "metrics": "/metrics/summary"
    }


@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health():
    if not engine.is_model_ready():
        logger.error("Health check failed: Model artifact not initialized")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service Unhealthy: Model artifact not loaded"
        )
    metadata = engine.get_model_metadata()
    return {
        "status": "ok",
        "model_ready": True,
        "model_version": metadata.get("version", "unknown"),
        "is_baseline_educational": metadata.get("is_baseline_educational", True)
    }


@app.post("/predict", response_model=PredictionOutput, tags=["Inference"])
def create_prediction(body: PredictionInput):
    logger.info("Executing single prediction request for tenure=%d months", body.tenure_months)
    try:
        result = predict(body.tenure_months, body.monthly_charges_usd)
        
        try:
            cid = body.customer_id if body.customer_id and body.customer_id.strip() else "SINGLE-USER"
            database.insert_prediction(
                prediction_type="single",
                customer_id=cid,
                tenure_months=body.tenure_months,
                monthly_charges_usd=body.monthly_charges_usd,
                churn_probability=result["churn_probability"],
                prediction=result["prediction"],
                predicted_class=result["predicted_class"],
                model_version=result["model_version"]
            )
        except Exception as db_err:
            logger.error("Failed to log single prediction to history database: %s", db_err)

        return result
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
    except Exception as exc:
        logger.error("Inference execution failure: %s", str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Model inference execution failure"
        )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
def create_batch_prediction(body: BatchPredictionRequest):
    logger.info("Executing batch prediction request for %d records", len(body.batch))
    results: List[BatchPredictionItemResponse] = []
    db_records: List[Dict[str, Any]] = []
    model_ver = "unknown"
    try:
        for idx, item in enumerate(body.batch):
            cid = item.customer_id if item.customer_id is not None and str(item.customer_id).strip() != "" else f"ROW-{idx + 1}"
            pred = predict(item.tenure_months, item.monthly_charges_usd)
            model_ver = pred.get("model_version", "unknown")
            item_resp = BatchPredictionItemResponse(
                index=idx,
                customer_id=cid,
                tenure_months=item.tenure_months,
                monthly_charges_usd=item.monthly_charges_usd,
                churn_probability=pred["churn_probability"],
                prediction=pred["prediction"],
                predicted_class=pred["predicted_class"],
                model_version=model_ver
            )
            results.append(item_resp)
            db_records.append({
                "customer_id": cid,
                "tenure_months": item.tenure_months,
                "monthly_charges_usd": item.monthly_charges_usd,
                "churn_probability": pred["churn_probability"],
                "prediction": pred["prediction"],
                "predicted_class": pred["predicted_class"],
                "model_version": model_ver
            })

        try:
            database.insert_batch_predictions(db_records)
        except Exception as db_err:
            logger.error("Failed to log batch predictions to history database: %s", db_err)

        return BatchPredictionResponse(
            total_processed=len(results),
            model_version=model_ver,
            predictions=results
        )
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
    except Exception as exc:
        logger.error("Batch inference execution failure: %s", str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Batch model inference execution failure"
        )


# --- History Endpoints ---

@app.get("/history", tags=["History"])
def get_prediction_history(
    limit: int = Query(100, ge=1, le=1000, description="Max records to return"),
    offset: int = Query(0, ge=0, description="Number of records to skip"),
    start_date: Optional[str] = Query(None, description="Start date filter (YYYY-MM-DD)"),
    end_date: Optional[str] = Query(None, description="End date filter (YYYY-MM-DD)"),
    prediction_type: Optional[str] = Query(None, description="Filter by type ('single' or 'batch')"),
    risk_category: Optional[str] = Query(None, description="Filter by risk ('high' or 'low')"),
    customer_id: Optional[str] = Query(None, description="Search by customer ID")
):
    try:
        data = database.get_history(
            limit=limit,
            offset=offset,
            start_date=start_date,
            end_date=end_date,
            prediction_type=prediction_type,
            risk_category=risk_category,
            customer_id=customer_id
        )
        return data
    except Exception as exc:
        logger.error("Failed to query prediction history: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not retrieve prediction history"
        )


@app.delete("/history", tags=["History"])
def clear_prediction_history(
    confirmed: bool = Query(False, description="Explicit confirmation required to clear all records")
):
    if not confirmed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Confirmation required: pass 'confirmed=true' to delete prediction history."
        )
    try:
        deleted = database.clear_history()
        logger.info("Cleared %d prediction history records", deleted)
        return {"status": "ok", "deleted_records": deleted}
    except Exception as exc:
        logger.error("Failed to clear prediction history: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not clear prediction history"
        )


# --- Monitoring & Observability Endpoints ---

@app.get("/metrics/summary", tags=["Observability"])
def get_metrics_summary():
    """Returns operational observability summary: requests, rates, latencies, and uptime."""
    m_ready = engine.is_model_ready()
    m_ver = "unknown"
    try:
        m_ver = engine.get_model_metadata().get("version", "unknown")
    except Exception:
        pass
    return monitoring.get_summary(model_ready=m_ready, model_version=m_ver)


@app.get("/metrics/recent", tags=["Observability"])
def get_metrics_recent():
    """Returns bounded buffer of recent request and error events (no sensitive payload data)."""
    return monitoring.get_recent()
