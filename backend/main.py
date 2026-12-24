"""
Step 4B: FastAPI REST API Server for Ethical Customer Churn Platform
Modules applied:
  - Development of Enterprise Applications I (REST API, Pydantic Validation, CORS, Lifespan)
  - IT Solutions Architecture (Multi-tier Frontend <-> REST API <-> ML + SQLite)
  - Ethics in Data Science & Security (Auth, PII Masking Preview, Fairness Audit API)

Run locally:
  cd backend
  uvicorn main:app --reload --port 8000
Interactive Swagger Docs:
  http://localhost:8000/docs
"""

from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Any, Dict, Literal, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.auth import create_access_token, get_current_user
from src.database import (
    DEFAULT_CSV_PATH,
    DEFAULT_DB_PATH,
    authenticate_user,
    get_overview_stats,
    get_recent_predictions,
    init_db,
    load_csv_to_db,
    log_prediction,
)
from src.fairness import run_fairness_audit
from src.privacy import get_masking_preview
from src.train_model import (
    DEFAULT_MODEL_PATH,
    load_or_train_model,
    predict_customer_churn,
)

# Configurable paths (uses writable /tmp on Vercel serverless; allows test isolation)
IS_VERCEL = bool(os.getenv("VERCEL"))
DB_PATH: Path = Path("/tmp/churn_platform.db") if IS_VERCEL else DEFAULT_DB_PATH
CSV_PATH: Path = DEFAULT_CSV_PATH
MODEL_PATH: Path = Path("/tmp/churn_model.pkl") if IS_VERCEL else DEFAULT_MODEL_PATH

# In-memory cache populated on startup for fast API responses
APP_STATE: Dict[str, Any] = {
    "initialized_db": None,
    "model_bundle": None,
    "fairness_report": None,
    "pii_preview": [],
}

SAMPLE_RAW_IDS = [
    "7590-VHVEG",
    "5575-GNVDE",
    "3668-QPYBK",
    "7795-CFOCW",
    "9237-HQITU",
]


def ensure_initialized(force: bool = False) -> None:
    """Ensure SQLite DB, ML model, and Fairness Audit are ready (works in lifespan & serverless)."""
    if (
        not force
        and APP_STATE["model_bundle"] is not None
        and APP_STATE["initialized_db"] == str(DB_PATH)
    ):
        return

    init_db(DB_PATH)
    stats = get_overview_stats(DB_PATH)
    if stats["total_customers"] == 0:
        load_csv_to_db(csv_path=CSV_PATH, db_path=DB_PATH)

    APP_STATE["model_bundle"] = load_or_train_model(
        model_path=MODEL_PATH, csv_path=CSV_PATH
    )
    APP_STATE["fairness_report"] = run_fairness_audit(
        csv_path=CSV_PATH, model_path=MODEL_PATH
    )
    APP_STATE["pii_preview"] = get_masking_preview(SAMPLE_RAW_IDS)
    APP_STATE["initialized_db"] = str(DB_PATH)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite DB, load ML model, and precompute Fairness Audit on startup."""
    ensure_initialized(force=True)
    yield


app = FastAPI(
    title="Ethical Customer Churn Prediction API",
    description=(
        "REST API powering the Ethical Customer Churn Platform "
        "(NSBM BSc Hons Data Science — React + FastAPI + Scikit-learn + SQLite)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Configure CORS for local React (Vite) dev server and Vercel / custom production origins
allowed_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]
extra_origin = os.getenv("FRONTEND_ORIGIN", "")
for origin in extra_origin.split(","):
    cleaned = origin.strip().rstrip("/")
    if cleaned and cleaned not in allowed_origins:
        allowed_origins.append(cleaned)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Pydantic Schemas (Input Validation) ---

class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, examples=["analyst"])
    password: str = Field(..., min_length=1, examples=["nsbm2026"])


class PredictRequest(BaseModel):
    gender: Literal["Female", "Male"] = "Female"
    SeniorCitizen: Literal[0, 1] = 0
    Partner: Literal["Yes", "No"] = "No"
    Dependents: Literal["Yes", "No"] = "No"
    tenure: int = Field(..., ge=0, le=100, examples=[3])
    Contract: Literal["Month-to-month", "One year", "Two year"] = "Month-to-month"
    InternetService: Literal["DSL", "Fiber optic", "No"] = "Fiber optic"
    OnlineSecurity: Literal["Yes", "No", "No internet service"] = "No"
    TechSupport: Literal["Yes", "No", "No internet service"] = "No"
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = "Electronic check"
    MonthlyCharges: float = Field(..., gt=0, le=500, examples=[89.5])
    TotalCharges: Optional[float] = Field(default=None, ge=0)


# --- Public Endpoints ---

@app.get("/api/health", tags=["System"])
def health_check() -> Dict[str, Any]:
    """Verify that the API, SQLite database, and ML model are ready."""
    ensure_initialized()
    stats = get_overview_stats(DB_PATH)
    bundle = APP_STATE["model_bundle"]
    return {
        "status": "ok",
        "model_loaded": bundle["best_model_name"] if bundle else None,
        "customers_in_db": stats["total_customers"],
    }


@app.post("/api/login", tags=["Authentication"])
def login(payload: LoginRequest) -> Dict[str, Any]:
    """Authenticate an analyst/admin user against SQLite PBKDF2 password hashes."""
    ensure_initialized()
    user = authenticate_user(payload.username, payload.password, db_path=DB_PATH)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
        )
    token = create_access_token(username=user["username"], role=user["role"])
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": user,
    }


# --- Protected Endpoints (Require Bearer Token) ---

@app.get("/api/me", tags=["Authentication"])
def read_current_user(
    current_user: Dict[str, str] = Depends(get_current_user),
) -> Dict[str, str]:
    """Return the currently authenticated user profile."""
    return current_user


@app.get("/api/dashboard/overview", tags=["Dashboard"])
def dashboard_overview(
    _current_user: Dict[str, str] = Depends(get_current_user),
) -> Dict[str, Any]:
    """Return SQL KPIs, contract churn rates, masked customer samples, and model metrics."""
    ensure_initialized()
    stats = get_overview_stats(DB_PATH)
    bundle = APP_STATE["model_bundle"]
    return {
        **stats,
        "best_model_name": bundle["best_model_name"],
        "metrics_comparison": bundle["metrics_comparison"],
        "global_feature_importance": bundle["global_feature_importance"],
    }


@app.post("/api/predict", tags=["Prediction"])
def predict_churn(
    payload: PredictRequest,
    current_user: Dict[str, str] = Depends(get_current_user),
) -> Dict[str, Any]:
    """Predict customer churn risk, explain Top 3 reasons, and log to SQLite."""
    ensure_initialized()
    customer_dict = payload.model_dump()
    prediction = predict_customer_churn(
        customer_dict, bundle=APP_STATE["model_bundle"]
    )

    log_id = log_prediction(
        predicted_by=current_user["username"],
        gender=payload.gender,
        senior_citizen=payload.SeniorCitizen,
        tenure=payload.tenure,
        contract=payload.Contract,
        monthly_charges=payload.MonthlyCharges,
        churn_probability=prediction["churn_probability"],
        risk_level=prediction["risk_level"],
        top_reasons=prediction["top_reasons"],
        db_path=DB_PATH,
    )

    return {
        "log_id": log_id,
        "predicted_by": current_user["username"],
        **prediction,
    }


@app.get("/api/predictions/recent", tags=["Prediction"])
def recent_predictions(
    limit: int = Query(default=10, ge=1, le=50),
    _current_user: Dict[str, str] = Depends(get_current_user),
) -> Dict[str, Any]:
    """Fetch recent churn prediction audit logs stored in SQLite."""
    ensure_initialized()
    logs = get_recent_predictions(limit=limit, db_path=DB_PATH)
    return {"count": len(logs), "logs": logs}


@app.get("/api/fairness/audit", tags=["Ethics & Fairness"])
def fairness_audit(
    _current_user: Dict[str, str] = Depends(get_current_user),
) -> Dict[str, Any]:
    """Return Gender & SeniorCitizen fairness audit, Unawareness experiment, and PII preview."""
    ensure_initialized()
    return {
        **APP_STATE["fairness_report"],
        "pii_masking_preview": APP_STATE["pii_preview"],
    }
