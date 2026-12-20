import os
from datetime import datetime, timezone
from contextlib import asynccontextmanager
import pandas as pd
import mlflow.sklearn
from fastapi import FastAPI, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    Float,
    String,
    DateTime,
)
from sqlalchemy.orm import declarative_base, sessionmaker

from src.config import (
    MLFLOW_TRACKING_URI,
    MLFLOW_S3_ENDPOINT_URL,
    AWS_ACCESS_KEY_ID,
    AWS_SECRET_ACCESS_KEY,
    MODEL_NAME,
    DATABASE_URL,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)

# S3 / MinIO env configuration
os.environ["MLFLOW_S3_ENDPOINT_URL"] = MLFLOW_S3_ENDPOINT_URL
os.environ["AWS_ACCESS_KEY_ID"] = AWS_ACCESS_KEY_ID
os.environ["AWS_SECRET_ACCESS_KEY"] = AWS_SECRET_ACCESS_KEY

# Database Setup (SQLAlchemy)
engine = create_engine(DATABASE_URL, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class InferenceLog(Base):
    __tablename__ = "inference_logs"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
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


# Global model holder
model_registry_cache = {"model": None, "uri": f"models:/{MODEL_NAME}@champion"}


def load_champion_model():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model_uri = f"models:/{MODEL_NAME}@champion"
    print(f"Loading model from {model_uri}...")
    model_registry_cache["model"] = mlflow.sklearn.load_model(model_uri)
    print("Champion model loaded successfully.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Create inference_logs table if it doesn't exist
    Base.metadata.create_all(bind=engine)
    try:
        load_champion_model()
    except Exception as exc:
        print(f"Warning: Could not load champion model on startup: {exc}")
    yield


app = FastAPI(title="Telco Churn Inference API", version="1.0.0", lifespan=lifespan)


class CustomerFeatures(BaseModel):
    tenure: int = Field(..., ge=0, example=12)
    MonthlyCharges: float = Field(..., gt=0, example=75.5)
    TotalCharges: float = Field(..., ge=0, example=906.0)
    Contract: str = Field(..., example="Month-to-month")
    InternetService: str = Field(..., example="Fiber optic")
    PaymentMethod: str = Field(..., example="Electronic check")
    PaperlessBilling: str = Field(..., example="Yes")
    TechSupport: str = Field(..., example="No")


class PredictionResponse(BaseModel):
    churn_prediction: int
    churn_probability: float
    model_uri: str


def log_prediction_to_db(features: dict, prediction: int, probability: float):
    db = SessionLocal()
    try:
        record = InferenceLog(
            **features,
            prediction=prediction,
            churn_probability=probability,
        )
        db.add(record)
        db.commit()
    except Exception as e:
        db.rollback()
        print(f"Failed to log inference to Postgres: {e}")
    finally:
        db.close()


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model_registry_cache["model"] is not None,
        "model_uri": model_registry_cache["uri"],
    }


@app.post("/reload-model")
def reload_model():
    """Called by Airflow after promoting a new @champion model."""
    try:
        load_champion_model()
        return {"status": "reloaded", "model_uri": model_registry_cache["uri"]}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Reload failed: {exc}")


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures, background_tasks: BackgroundTasks):
    model = model_registry_cache.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run train.py first.")

    payload_dict = customer.model_dump()
    df_input = pd.DataFrame([payload_dict])[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

    pred = int(model.predict(df_input)[0])
    prob = float(model.predict_proba(df_input)[0][1])

    # Log asynchronously so client response stays fast
    background_tasks.add_task(log_prediction_to_db, payload_dict, pred, prob)

    return PredictionResponse(
        churn_prediction=pred,
        churn_probability=round(prob, 4),
        model_uri=model_registry_cache["uri"],
    )
