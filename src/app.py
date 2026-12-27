import os
from datetime import datetime, timezone
from typing import Optional

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    String,
    create_engine,
    text,
)
from sqlalchemy.orm import declarative_base, sessionmaker

from src.config import (
    CATEGORICAL_FEATURES,
    DATABASE_URL,
    MLFLOW_TRACKING_URI,
    MODEL_NAME,
    NUMERIC_FEATURES,
)

# ---------------------------------------------------------------------------
# Database Setup (PostgreSQL)
# ---------------------------------------------------------------------------
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class InferenceLog(Base):
    __tablename__ = "inference_logs"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc), index=True)
    tenure = Column(Integer, nullable=False)
    MonthlyCharges = Column(Float, nullable=False)
    TotalCharges = Column(Float, nullable=False)
    Contract = Column(String, nullable=False)
    InternetService = Column(String, nullable=False)
    PaymentMethod = Column(String, nullable=False)
    PaperlessBilling = Column(String, nullable=False)
    TechSupport = Column(String, nullable=False)
    prediction = Column(Integer, nullable=False)
    churn_probability = Column(Float, nullable=False)
    model_version = Column(String, nullable=True)
    # Human-in-the-Loop (HITL) columns
    needs_review = Column(Boolean, default=False, nullable=False)
    human_label = Column(Integer, nullable=True)


def init_db():
    """Creates tables and safely migrates new HITL columns if table already exists."""
    Base.metadata.create_all(bind=engine)
    with engine.begin() as conn:
        conn.execute(
            text(
                "ALTER TABLE inference_logs "
                "ADD COLUMN IF NOT EXISTS model_version VARCHAR;"
            )
        )
        conn.execute(
            text(
                "ALTER TABLE inference_logs "
                "ADD COLUMN IF NOT EXISTS needs_review BOOLEAN DEFAULT FALSE NOT NULL;"
            )
        )
        conn.execute(
            text(
                "ALTER TABLE inference_logs "
                "ADD COLUMN IF NOT EXISTS human_label INTEGER;"
            )
        )


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class CustomerFeatures(BaseModel):
    tenure: int = Field(..., ge=0, example=12)
    MonthlyCharges: float = Field(..., ge=0.0, example=79.85)
    TotalCharges: float = Field(..., ge=0.0, example=958.20)
    Contract: str = Field(..., example="Month-to-month")
    InternetService: str = Field(..., example="Fiber optic")
    PaymentMethod: str = Field(..., example="Electronic check")
    PaperlessBilling: str = Field(..., example="Yes")
    TechSupport: str = Field(..., example="No")


class PredictionResponse(BaseModel):
    log_id: int
    prediction: int
    churn_probability: float
    needs_review: bool
    model_version: Optional[str]


class HumanReviewSubmission(BaseModel):
    human_label: int = Field(..., ge=0, le=1, description="Verified ground truth: 0 (No Churn) or 1 (Churn)")


class RollbackRequest(BaseModel):
    target_version: str = Field(..., example="1", description="MLflow model version number to restore as @champion")


# ---------------------------------------------------------------------------
# FastAPI App & In-Memory Model State
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Self-Healing Telco Churn Inference API",
    description="Serves @champion MLflow model, logs telemetry, and supports HITL review & hot-reloading.",
    version="2.0.0",
)

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

model_state = {
    "model": None,
    "model_uri": f"models:/{MODEL_NAME}@champion",
    "version": None,
}

UNCERTAINTY_LOW = float(os.getenv("UNCERTAINTY_LOW", "0.35"))
UNCERTAINTY_HIGH = float(os.getenv("UNCERTAINTY_HIGH", "0.65"))


def load_champion_model() -> str:
    """Loads the current @champion model from MLflow + MinIO into memory."""
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
    uri = f"models:/{MODEL_NAME}@champion"

    loaded = mlflow.sklearn.load_model(
        uri,
        skops_trusted_types=[
            "xgboost.core.Booster",
            "xgboost.sklearn.XGBClassifier",
        ],
    )
    model_state["model"] = loaded
    model_state["model_uri"] = uri
    model_state["version"] = str(mv.version)
    return str(mv.version)


@app.on_event("startup")
def on_startup():
    init_db()
    try:
        version = load_champion_model()
        print(f"Startup: Loaded {MODEL_NAME} v{version} (@champion).")
    except Exception as exc:
        print(f"Startup warning: Could not load @champion yet ({exc}).")


# ---------------------------------------------------------------------------
# Endpoints: Health, Inference, Reload & Rollback
# ---------------------------------------------------------------------------
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model_state["model"] is not None,
        "model_uri": model_state["model_uri"],
        "model_version": model_state["version"],
    }


@app.post("/reload-model")
def reload_model():
    try:
        version = load_champion_model()
        return {
            "status": "reloaded",
            "model_uri": model_state["model_uri"],
            "model_version": version,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Reload failed: {exc}")


@app.post("/rollback-model")
def rollback_model(req: RollbackRequest):
    """Reassigns the @champion alias to an earlier version and reloads it immediately."""
    try:
        client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
        client.set_registered_model_alias(
            name=MODEL_NAME,
            alias="champion",
            version=req.target_version,
        )
        version = load_champion_model()
        return {
            "status": "rolled_back",
            "active_champion_version": version,
            "model_uri": model_state["model_uri"],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Rollback failed: {exc}")


@app.post("/predict", response_model=PredictionResponse)
def predict(features: CustomerFeatures):
    if model_state["model"] is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train a model and call POST /reload-model first.",
        )

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    input_df = pd.DataFrame([features.model_dump()])[feature_cols]

    proba = float(model_state["model"].predict_proba(input_df)[0][1])
    pred = int(proba >= 0.5)
    is_uncertain = UNCERTAINTY_LOW <= proba <= UNCERTAINTY_HIGH

    db = SessionLocal()
    try:
        log_entry = InferenceLog(
            **features.model_dump(),
            prediction=pred,
            churn_probability=proba,
            model_version=model_state["version"],
            needs_review=is_uncertain,
            human_label=None,
        )
        db.add(log_entry)
        db.commit()
        db.refresh(log_entry)
        log_id = log_entry.id
    finally:
        db.close()

    return PredictionResponse(
        log_id=log_id,
        prediction=pred,
        churn_probability=round(proba, 4),
        needs_review=is_uncertain,
        model_version=model_state["version"],
    )


# ---------------------------------------------------------------------------
# Human-in-the-Loop (HITL) Review Endpoints
# ---------------------------------------------------------------------------
@app.get("/review-queue")
def get_review_queue(limit: int = 25):
    """Fetches uncertain predictions awaiting human ground-truth verification."""
    db = SessionLocal()
    try:
        rows = (
            db.query(InferenceLog)
            .filter(InferenceLog.needs_review.is_(True), InferenceLog.human_label.is_(None))
            .order_by(InferenceLog.timestamp.desc())
            .limit(limit)
            .all()
        )
        return {
            "pending_count": len(rows),
            "items": [
                {
                    "id": r.id,
                    "timestamp": r.timestamp,
                    "tenure": r.tenure,
                    "MonthlyCharges": r.MonthlyCharges,
                    "TotalCharges": r.TotalCharges,
                    "Contract": r.Contract,
                    "InternetService": r.InternetService,
                    "PaymentMethod": r.PaymentMethod,
                    "PaperlessBilling": r.PaperlessBilling,
                    "TechSupport": r.TechSupport,
                    "model_prediction": r.prediction,
                    "churn_probability": round(r.churn_probability, 4),
                }
                for r in rows
            ],
        }
    finally:
        db.close()


@app.post("/review/{log_id}")
def submit_human_review(log_id: int, submission: HumanReviewSubmission):
    """Records a human-verified ground-truth label for future retraining."""
    db = SessionLocal()
    try:
        row = db.query(InferenceLog).filter(InferenceLog.id == log_id).first()
        if not row:
            raise HTTPException(status_code=404, detail=f"Inference log {log_id} not found.")

        row.human_label = submission.human_label
        row.needs_review = False
        db.commit()
        return {
            "status": "labeled",
            "log_id": log_id,
            "human_label": submission.human_label,
        }
    finally:
        db.close()