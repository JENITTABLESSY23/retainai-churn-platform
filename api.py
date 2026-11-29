"""
FastAPI Backend for End-to-End AI Churn Prediction Service.
Features:
- Strict Pydantic v2 input validation (forbids extra fields, non-finite floats, booleans, out-of-range values).
- Structured logging omitting sensitive customer data.
- Health / readiness check verifying model availability.
- Robust exception handling without leaking internal stack traces.
- CORS middleware for frontend and web client connectivity.
"""
import logging
from typing import Any, Dict
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

import engine
from engine import predict, is_model_ready, get_model_metadata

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
        "Provides strict validation, health readiness probing, and educational baseline provenance."
    ),
    version="1.0.0",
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


class PredictionInput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "tenure_months": 12,
                "monthly_charges_usd": 70.0
            }
        }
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


class HealthResponse(BaseModel):
    status: str
    model_ready: bool
    model_version: str
    is_baseline_educational: bool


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


@app.get("/", tags=["General"])
def root() -> Dict[str, Any]:
    return {
        "service": "Customer Churn Prediction API",
        "version": "1.0.0",
        "health": "/health",
        "documentation": "/docs"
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
    logger.info("Executing prediction request for tenure=%d months", body.tenure_months)
    try:
        result = predict(body.tenure_months, body.monthly_charges_usd)
        return result
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))
    except Exception as exc:
        logger.error("Inference execution failure: %s", str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Model inference execution failure"
        )
