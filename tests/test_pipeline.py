from unittest.mock import MagicMock, patch
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import src.app as app_module
from src.train import validate_training_data


# ---------------------------------------------------------------------------
# Fixtures: In-Memory SQLite DB & Mock Model (No External Services Needed)
# ---------------------------------------------------------------------------
@pytest.fixture()
def client():
    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    app_module.Base.metadata.create_all(bind=test_engine)

    mock_model = MagicMock()
    # Default probability 0.50 -> falls inside [0.35, 0.65] uncertainty zone
    mock_model.predict_proba.return_value = np.array([[0.50, 0.50]])

    with (
        patch.object(app_module, "engine", test_engine),
        patch.object(app_module, "SessionLocal", TestingSessionLocal),
        patch.dict(
            app_module.model_state,
            {"model": mock_model, "version": "1", "model_uri": "models:/test@champion"},
        ),
    ):
        yield TestClient(app_module.app), mock_model


SAMPLE_PAYLOAD = {
    "tenure": 6,
    "MonthlyCharges": 89.5,
    "TotalCharges": 537.0,
    "Contract": "Month-to-month",
    "InternetService": "Fiber optic",
    "PaymentMethod": "Electronic check",
    "PaperlessBilling": "Yes",
    "TechSupport": "No",
}


# ---------------------------------------------------------------------------
# FastAPI & HITL Review Queue Tests
# ---------------------------------------------------------------------------
def test_health_endpoint(client):
    test_client, _ = client
    resp = test_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert body["model_version"] == "1"


def test_predict_flags_uncertain_sample_for_hitl(client):
    test_client, mock_model = client
    mock_model.predict_proba.return_value = np.array([[0.48, 0.52]])

    resp = test_client.post("/predict", json=SAMPLE_PAYLOAD)
    assert resp.status_code == 200
    data = resp.json()
    assert data["prediction"] == 1
    assert data["churn_probability"] == 0.52
    assert data["needs_review"] is True

    # Verify item appears in HITL review queue
    queue_resp = test_client.get("/review-queue")
    assert queue_resp.status_code == 200
    assert queue_resp.json()["pending_count"] == 1
    log_id = queue_resp.json()["items"][0]["id"]

    # Submit human ground truth and confirm it leaves the pending queue
    review_resp = test_client.post(f"/review/{log_id}", json={"human_label": 0})
    assert review_resp.status_code == 200
    assert review_resp.json()["human_label"] == 0

    queue_after = test_client.get("/review-queue")
    assert queue_after.json()["pending_count"] == 0


def test_predict_confident_sample_skips_hitl_queue(client):
    test_client, mock_model = client
    mock_model.predict_proba.return_value = np.array([[0.90, 0.10]])

    resp = test_client.post("/predict", json=SAMPLE_PAYLOAD)
    assert resp.status_code == 200
    assert resp.json()["needs_review"] is False
    assert test_client.get("/review-queue").json()["pending_count"] == 0


def test_review_nonexistent_log_returns_404(client):
    test_client, _ = client
    resp = test_client.post("/review/99999", json={"human_label": 1})
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Data Validation Gate Tests
# ---------------------------------------------------------------------------
def test_validate_training_data_passes_valid_df():
    df = pd.DataFrame(
        {
            "tenure": [12] * 120,
            "MonthlyCharges": [70.0] * 120,
            "TotalCharges": [840.0] * 120,
            "Contract": ["Month-to-month"] * 120,
            "InternetService": ["Fiber optic"] * 120,
            "PaymentMethod": ["Electronic check"] * 120,
            "PaperlessBilling": ["Yes"] * 120,
            "TechSupport": ["No"] * 120,
            "Churn": [0, 1] * 60,
        }
    )
    validate_training_data(df)


def test_validate_training_data_blocks_nans_and_small_batches():
    small_df = pd.DataFrame({"tenure":, "Churn": [0, 1]})
    with pytest.raises(ValueError, match="too small"):
        validate_training_data(small_df)

    nan_df = pd.DataFrame(
        {
            "tenure": [12] * 120,
            "MonthlyCharges": [None] * 120,
            "TotalCharges": [840.0] * 120,
            "Contract": ["Month-to-month"] * 120,
            "InternetService": ["Fiber optic"] * 120,
            "PaymentMethod": ["Electronic check"] * 120,
            "PaperlessBilling": ["Yes"] * 120,
            "TechSupport": ["No"] * 120,
            "Churn": [0, 1] * 60,
        }
    )
    with pytest.raises(ValueError, match="NaN"):
        validate_training_data(nan_df)
