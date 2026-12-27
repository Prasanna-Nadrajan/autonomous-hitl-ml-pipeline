import json
import threading
from contextlib import asynccontextmanager
from typing import Any, Literal

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from src.config import (
    CATEGORICAL_FEATURES,
    CHALLENGER_ALIAS,
    CHAMPION_ALIAS,
    CONTRACT_TYPES,
    DRIFT_SHARE_THRESHOLD,
    DRIFT_WINDOW_SIZE,
    FEATURE_COLS,
    INTERNET_SERVICES,
    MLFLOW_TRACKING_URI,
    MODEL_NAME,
    NUMERIC_FEATURES,
    PAPERLESS_BILLING_OPTIONS,
    PAYMENT_METHODS,
    TECH_SUPPORT_OPTIONS,
    UNCERTAINTY_HIGH,
    UNCERTAINTY_LOW,
)
from src.db import (
    Base,
    DriftCheckLog,
    InferenceLog,
    ModelPromotionLog,
    SessionLocal,
    engine,
    get_db,
    get_or_create_pipeline_state,
    init_db,
    update_promotion_watermark,
    utcnow,
)
from src.drift import evaluate_drift

ContractLiteral = Literal[CONTRACT_TYPES]  # type: ignore[valid-type]
InternetServiceLiteral = Literal[INTERNET_SERVICES]  # type: ignore[valid-type]
PaymentMethodLiteral = Literal[PAYMENT_METHODS]  # type: ignore[valid-type]
PaperlessBillingLiteral = Literal[PAPERLESS_BILLING_OPTIONS]  # type: ignore[valid-type]
TechSupportLiteral = Literal[TECH_SUPPORT_OPTIONS]  # type: ignore[valid-type]


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------
class CustomerFeatures(BaseModel):
    tenure: int = Field(..., ge=0, json_schema_extra={"example": 12})
    MonthlyCharges: float = Field(..., ge=0.0, json_schema_extra={"example": 79.85})
    TotalCharges: float = Field(..., ge=0.0, json_schema_extra={"example": 958.20})
    Contract: ContractLiteral = Field(..., json_schema_extra={"example": "Month-to-month"})
    InternetService: InternetServiceLiteral = Field(..., json_schema_extra={"example": "Fiber optic"})
    PaymentMethod: PaymentMethodLiteral = Field(..., json_schema_extra={"example": "Electronic check"})
    PaperlessBilling: PaperlessBillingLiteral = Field(..., json_schema_extra={"example": "Yes"})
    TechSupport: TechSupportLiteral = Field(..., json_schema_extra={"example": "No"})


class BatchPredictionRequest(BaseModel):
    records: list[CustomerFeatures] = Field(..., min_length=1, max_length=500)


class PredictionResponse(BaseModel):
    log_id: int
    prediction: int
    churn_probability: float
    needs_review: bool
    model_version: str | None


class BatchPredictionResponse(BaseModel):
    count: int
    uncertain_count: int
    model_version: str | None
    predictions: list[PredictionResponse]


class HumanReviewSubmission(BaseModel):
    human_label: int = Field(..., ge=0, le=1, description="Verified ground truth: 0 (No Churn) or 1 (Churn)")


class RollbackRequest(BaseModel):
    target_version: str = Field(
        ...,
        json_schema_extra={"example": "1"},
        description="MLflow model version number to restore as @champion",
    )


class DriftCheckRequest(BaseModel):
    window_size: int = Field(default=DRIFT_WINDOW_SIZE, ge=10, le=5000)
    drift_share_threshold: float = Field(default=DRIFT_SHARE_THRESHOLD, gt=0.0, le=1.0)
    ignore_watermark: bool = False
    save_html: bool = False


# ---------------------------------------------------------------------------
# Thread-Safe In-Memory Model State & Lifespan
# ---------------------------------------------------------------------------
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

_model_lock = threading.RLock()
model_state: dict[str, Any] = {
    "model": None,
    "model_uri": f"models:/{MODEL_NAME}@{CHAMPION_ALIAS}",
    "version": None,
}


def _get_model_snapshot() -> tuple[Any | None, str | None, str]:
    with _model_lock:
        return model_state["model"], model_state["version"], model_state["model_uri"]


def load_champion_model() -> str:
    """Loads the current @champion model from MLflow + MinIO and swaps it atomically."""
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    mv = client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
    uri = f"models:/{MODEL_NAME}@{CHAMPION_ALIAS}"
    loaded = mlflow.sklearn.load_model(uri)

    with _model_lock:
        model_state["model"] = loaded
        model_state["model_uri"] = uri
        model_state["version"] = str(mv.version)
    return str(mv.version)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    try:
        version = load_champion_model()
        print(f"Startup: Loaded {MODEL_NAME} v{version} (@{CHAMPION_ALIAS}).")
    except Exception as exc:
        print(f"Startup warning: Could not load @{CHAMPION_ALIAS} yet ({exc}).")
    yield


app = FastAPI(
    title="Self-Healing Telco Churn Inference API",
    description=(
        "Serves @champion MLflow model, logs telemetry, monitors drift, "
        "and supports HITL review & hot-reloading."
    ),
    version="2.1.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Endpoints: Health, Inference, Reload & Rollback
# ---------------------------------------------------------------------------
@app.get("/health")
def health_check():
    model, version, model_uri = _get_model_snapshot()
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_uri": model_uri,
        "model_version": version,
    }


@app.post("/reload-model")
def reload_model():
    try:
        version = load_champion_model()
        _, _, model_uri = _get_model_snapshot()
        return {
            "status": "reloaded",
            "model_uri": model_uri,
            "model_version": version,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Reload failed: {exc}") from exc


@app.post("/rollback-model")
def rollback_model(req: RollbackRequest, db: Session = Depends(get_db)):
    """Validates target version, pre-loads it, reassigns @champion, and swaps it atomically."""
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    try:
        mv = client.get_model_version(name=MODEL_NAME, version=req.target_version)
    except Exception as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{MODEL_NAME}' version '{req.target_version}' not found: {exc}",
        ) from exc

    try:
        previous_version = _get_model_snapshot()[1]
        candidate_model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{mv.version}")
        client.set_registered_model_alias(
            name=MODEL_NAME,
            alias=CHAMPION_ALIAS,
            version=str(mv.version),
        )
        uri = f"models:/{MODEL_NAME}@{CHAMPION_ALIAS}"
        with _model_lock:
            model_state["model"] = candidate_model
            model_state["model_uri"] = uri
            model_state["version"] = str(mv.version)

        db.add(
            ModelPromotionLog(
                model_name=MODEL_NAME,
                model_version=str(mv.version),
                previous_version=previous_version,
                trigger_source="rollback",
                reviewer_notes=f"Rolled back to v{mv.version} via API",
            )
        )
        update_promotion_watermark(db, model_version=str(mv.version))
        db.commit()

        return {
            "status": "rolled_back",
            "active_champion_version": str(mv.version),
            "model_uri": uri,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Rollback failed: {exc}") from exc


@app.post("/predict", response_model=PredictionResponse)
def predict(features: CustomerFeatures, db: Session = Depends(get_db)):
    model, version, _ = _get_model_snapshot()
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train a model and call POST /reload-model first.",
        )

    payload = features.model_dump()
    input_df = pd.DataFrame([payload])[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    proba = float(model.predict_proba(input_df)[0][1])
    pred = int(proba >= 0.5)
    is_uncertain = UNCERTAINTY_LOW <= proba <= UNCERTAINTY_HIGH

    log_entry = InferenceLog(
        **payload,
        prediction=pred,
        churn_probability=proba,
        model_version=version,
        needs_review=is_uncertain,
        human_label=None,
    )
    db.add(log_entry)
    db.commit()
    db.refresh(log_entry)

    return PredictionResponse(
        log_id=log_entry.id,
        prediction=pred,
        churn_probability=round(proba, 4),
        needs_review=is_uncertain,
        model_version=version,
    )


@app.post("/predict-batch", response_model=BatchPredictionResponse)
def predict_batch(req: BatchPredictionRequest, db: Session = Depends(get_db)):
    model, version, _ = _get_model_snapshot()
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train a model and call POST /reload-model first.",
        )

    payloads = [item.model_dump() for item in req.records]
    input_df = pd.DataFrame(payloads)[FEATURE_COLS]
    probas = model.predict_proba(input_df)[:, 1]

    entries: list[InferenceLog] = []
    uncertain_count = 0
    for payload, raw_proba in zip(payloads, probas):
        proba = float(raw_proba)
        pred = int(proba >= 0.5)
        is_uncertain = UNCERTAINTY_LOW <= proba <= UNCERTAINTY_HIGH
        if is_uncertain:
            uncertain_count += 1
        entries.append(
            InferenceLog(
                **payload,
                prediction=pred,
                churn_probability=proba,
                model_version=version,
                needs_review=is_uncertain,
                human_label=None,
            )
        )

    db.add_all(entries)
    db.commit()
    for entry in entries:
        db.refresh(entry)

    results = [
        PredictionResponse(
            log_id=entry.id,
            prediction=entry.prediction,
            churn_probability=round(entry.churn_probability, 4),
            needs_review=entry.needs_review,
            model_version=version,
        )
        for entry in entries
    ]
    return BatchPredictionResponse(
        count=len(results),
        uncertain_count=uncertain_count,
        model_version=version,
        predictions=results,
    )


# ---------------------------------------------------------------------------
# Human-in-the-Loop (HITL) Review Endpoints
# ---------------------------------------------------------------------------
@app.get("/review-queue")
def get_review_queue(
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    """Fetches uncertain predictions awaiting human ground-truth verification with accurate total count."""
    base_filter = (InferenceLog.needs_review.is_(True), InferenceLog.human_label.is_(None))
    total_pending = db.query(func.count(InferenceLog.id)).filter(*base_filter).scalar() or 0
    rows = (
        db.query(InferenceLog)
        .filter(*base_filter)
        .order_by(InferenceLog.timestamp.desc(), InferenceLog.id.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    return {
        "pending_count": int(total_pending),
        "returned_count": len(rows),
        "limit": limit,
        "offset": offset,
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
                "model_version": r.model_version,
            }
            for r in rows
        ],
    }


@app.post("/review/{log_id}")
def submit_human_review(log_id: int, submission: HumanReviewSubmission, db: Session = Depends(get_db)):
    """Records a human-verified ground-truth label for future retraining."""
    row = db.query(InferenceLog).filter(InferenceLog.id == log_id).first()
    if not row:
        raise HTTPException(status_code=404, detail=f"Inference log {log_id} not found.")

    row.human_label = submission.human_label
    row.needs_review = False
    row.reviewed_at = utcnow()
    db.commit()
    return {
        "status": "labeled",
        "log_id": log_id,
        "human_label": submission.human_label,
        "reviewed_at": row.reviewed_at,
    }


# ---------------------------------------------------------------------------
# Observability, Drift & Registry Control Plane Endpoints
# ---------------------------------------------------------------------------
@app.get("/models")
def list_registered_models():
    """Lists registered MLflow model versions, aliases, and metrics."""
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    try:
        try:
            reg_model = client.get_registered_model(MODEL_NAME)
        except MlflowException as exc:
            if "RESOURCE_DOES_NOT_EXIST" in str(exc):
                return {
                    "model_name": MODEL_NAME,
                    "champion_version": None,
                    "challenger_version": None,
                    "versions": [],
                }
            raise

        aliases_by_version: dict[str, list[str]] = {}
        for alias, ver in (reg_model.aliases or {}).items():
            aliases_by_version.setdefault(str(ver), []).append(alias)

        versions = client.search_model_versions(f"name='{MODEL_NAME}'")
        items = []
        for mv in sorted(versions, key=lambda v: int(v.version), reverse=True):
            metrics = {}
            params = {}
            try:
                run = client.get_run(mv.run_id)
                metrics = {k: round(float(v), 4) for k, v in run.data.metrics.items()}
                params = dict(run.data.params)
            except Exception:
                pass
            ver_str = str(mv.version)
            items.append(
                {
                    "version": ver_str,
                    "aliases": aliases_by_version.get(ver_str, []),
                    "status": mv.status,
                    "run_id": mv.run_id,
                    "metrics": metrics,
                    "params": params,
                }
            )
        return {
            "model_name": MODEL_NAME,
            "champion_version": (reg_model.aliases or {}).get(CHAMPION_ALIAS),
            "challenger_version": (reg_model.aliases or {}).get(CHALLENGER_ALIAS),
            "versions": items,
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"MLflow query failed: {exc}") from exc


@app.get("/drift/status")
def get_drift_status(limit: int = Query(default=10, ge=1, le=100), db: Session = Depends(get_db)):
    """Returns pipeline drift watermark and recent drift check telemetry."""
    state = get_or_create_pipeline_state(db)
    checks = db.query(DriftCheckLog).order_by(DriftCheckLog.id.desc()).limit(limit).all()
    return {
        "watermark": {
            "last_promoted_log_id": state.last_promoted_log_id,
            "last_checked_log_id": state.last_checked_log_id,
            "last_promotion_at": state.last_promotion_at,
            "active_champion_version": state.active_champion_version,
        },
        "checks": [
            {
                "id": c.id,
                "checked_at": c.checked_at,
                "sample_count": c.sample_count,
                "min_log_id": c.min_log_id,
                "max_log_id": c.max_log_id,
                "drifted": c.drifted,
                "data_drifted": c.data_drifted,
                "concept_drifted": c.concept_drifted,
                "drift_share": c.drift_share,
                "drifted_columns_count": c.drifted_columns_count,
                "total_features": c.total_features,
                "drifted_columns": json.loads(c.drifted_columns_json or "[]"),
                "feature_details": json.loads(c.feature_scores_json or "[]"),
                "hitl_sample_count": c.hitl_sample_count,
                "hitl_accuracy": c.hitl_accuracy,
                "trigger_reason": c.trigger_reason,
            }
            for c in checks
        ],
    }


@app.post("/drift/check")
def trigger_drift_check(req: DriftCheckRequest, db: Session = Depends(get_db)):
    """Runs an on-demand drift check and persists telemetry."""
    try:
        report = evaluate_drift(
            window_size=req.window_size,
            drift_share_threshold=req.drift_share_threshold,
            respect_watermark=not req.ignore_watermark,
            persist=True,
            save_html=req.save_html,
            db=db,
        )
        db.commit()
        return report.to_dict()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Drift check failed: {exc}") from exc


@app.get("/metrics/summary")
def get_metrics_summary(db: Session = Depends(get_db)):
    """Returns live inference, HITL, and promotion KPIs."""
    _, active_version, _ = _get_model_snapshot()
    total_predictions = db.query(func.count(InferenceLog.id)).scalar() or 0
    uncertain_total = (
        db.query(func.count(InferenceLog.id))
        .filter(InferenceLog.churn_probability.between(UNCERTAINTY_LOW, UNCERTAINTY_HIGH))
        .scalar()
        or 0
    )
    pending_review = (
        db.query(func.count(InferenceLog.id))
        .filter(InferenceLog.needs_review.is_(True), InferenceLog.human_label.is_(None))
        .scalar()
        or 0
    )
    labeled_rows = (
        db.query(InferenceLog.prediction, InferenceLog.human_label)
        .filter(InferenceLog.human_label.is_not(None))
        .all()
    )
    labeled_count = len(labeled_rows)
    live_hitl_accuracy = (
        round(sum(1 for pred, label in labeled_rows if int(pred) == int(label)) / labeled_count, 4)
        if labeled_count > 0
        else None
    )

    state = get_or_create_pipeline_state(db)
    promotions = db.query(ModelPromotionLog).order_by(ModelPromotionLog.id.desc()).limit(10).all()

    return {
        "active_champion_version": active_version or state.active_champion_version,
        "total_predictions": int(total_predictions),
        "uncertain_predictions": int(uncertain_total),
        "uncertain_rate": round(uncertain_total / total_predictions, 4) if total_predictions else 0.0,
        "pending_review_count": int(pending_review),
        "labeled_count": labeled_count,
        "live_hitl_accuracy": live_hitl_accuracy,
        "last_promoted_log_id": state.last_promoted_log_id,
        "last_promotion_at": state.last_promotion_at,
        "recent_promotions": [
            {
                "id": p.id,
                "promoted_at": p.promoted_at,
                "model_version": p.model_version,
                "previous_version": p.previous_version,
                "challenger_roc_auc": p.challenger_roc_auc,
                "champion_roc_auc": p.champion_roc_auc,
                "roc_auc_delta": p.roc_auc_delta,
                "trigger_source": p.trigger_source,
                "reviewer_notes": p.reviewer_notes,
            }
            for p in promotions
        ],
    }


__all__ = [
    "Base",
    "InferenceLog",
    "SessionLocal",
    "app",
    "engine",
    "init_db",
    "load_champion_model",
    "model_state",
]
