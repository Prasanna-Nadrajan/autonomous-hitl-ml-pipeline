from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import src.app as app_module
from src.db import PipelineState, get_db, init_db


@pytest.fixture()
def client():
    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    testing_session_local = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    init_db(test_engine)

    def override_get_db():
        db = testing_session_local()
        try:
            yield db
        finally:
            db.close()

    mock_model = MagicMock()
    mock_model.predict_proba.return_value = np.array([[0.50, 0.50]])

    app_module.app.dependency_overrides[get_db] = override_get_db
    try:
        with (
            patch.object(app_module, "engine", test_engine),
            patch.object(app_module, "SessionLocal", testing_session_local),
            patch.dict(
                app_module.model_state,
                {"model": mock_model, "version": "1", "model_uri": "models:/test@champion"},
            ),
        ):
            yield TestClient(app_module.app), mock_model, testing_session_local
    finally:
        app_module.app.dependency_overrides.clear()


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


def test_health_endpoint(client):
    test_client, _, _ = client
    resp = test_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert body["model_version"] == "1"


def test_predict_returns_503_when_model_not_loaded(client):
    test_client, _, _ = client
    with patch.dict(app_module.model_state, {"model": None, "version": None}):
        resp = test_client.post("/predict", json=SAMPLE_PAYLOAD)
    assert resp.status_code == 503


def test_predict_rejects_invalid_categorical_literal(client):
    test_client, _, _ = client
    bad_payload = {**SAMPLE_PAYLOAD, "Contract": "Five year"}
    resp = test_client.post("/predict", json=bad_payload)
    assert resp.status_code == 422


def test_predict_flags_uncertain_sample_for_hitl(client):
    test_client, mock_model, _ = client
    mock_model.predict_proba.return_value = np.array([[0.48, 0.52]])

    resp = test_client.post("/predict", json=SAMPLE_PAYLOAD)
    assert resp.status_code == 200
    data = resp.json()
    assert data["prediction"] == 1
    assert data["churn_probability"] == 0.52
    assert data["needs_review"] is True

    queue_resp = test_client.get("/review-queue")
    assert queue_resp.status_code == 200
    assert queue_resp.json()["pending_count"] == 1
    log_id = queue_resp.json()["items"][0]["id"]

    review_resp = test_client.post(f"/review/{log_id}", json={"human_label": 0})
    assert review_resp.status_code == 200
    assert review_resp.json()["human_label"] == 0
    assert review_resp.json()["reviewed_at"] is not None

    queue_after = test_client.get("/review-queue")
    assert queue_after.json()["pending_count"] == 0


def test_review_queue_reports_true_pending_count_with_pagination(client):
    test_client, mock_model, _ = client
    mock_model.predict_proba.return_value = np.array([[0.50, 0.50]])

    for _ in range(5):
        assert test_client.post("/predict", json=SAMPLE_PAYLOAD).status_code == 200

    page1 = test_client.get("/review-queue?limit=2&offset=0").json()
    assert page1["pending_count"] == 5
    assert page1["returned_count"] == 2
    assert len(page1["items"]) == 2

    page2 = test_client.get("/review-queue?limit=2&offset=2").json()
    assert page2["pending_count"] == 5
    assert page2["returned_count"] == 2
    assert page1["items"][0]["id"] != page2["items"][0]["id"]


def test_predict_confident_sample_skips_hitl_queue(client):
    test_client, mock_model, _ = client
    mock_model.predict_proba.return_value = np.array([[0.90, 0.10]])

    resp = test_client.post("/predict", json=SAMPLE_PAYLOAD)
    assert resp.status_code == 200
    assert resp.json()["needs_review"] is False
    assert test_client.get("/review-queue").json()["pending_count"] == 0


def test_predict_batch_logs_all_records(client):
    test_client, mock_model, _ = client
    mock_model.predict_proba.return_value = np.array(
        [
            [0.90, 0.10],
            [0.45, 0.55],
            [0.20, 0.80],
        ]
    )

    resp = test_client.post("/predict-batch", json={"records": [SAMPLE_PAYLOAD] * 3})
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 3
    assert body["uncertain_count"] == 1
    assert len(body["predictions"]) == 3
    assert body["predictions"][1]["needs_review"] is True


def test_review_nonexistent_log_returns_404(client):
    test_client, _, _ = client
    resp = test_client.post("/review/99999", json={"human_label": 1})
    assert resp.status_code == 404


def test_reload_model_swaps_version_atomically(client):
    test_client, _, _ = client
    new_model = MagicMock()
    mock_client = MagicMock()
    mock_client.get_model_version_by_alias.return_value = SimpleNamespace(version="4")

    with (
        patch("src.app.MlflowClient", return_value=mock_client),
        patch("src.app.mlflow.sklearn.load_model", return_value=new_model),
    ):
        resp = test_client.post("/reload-model")

    assert resp.status_code == 200
    assert resp.json()["model_version"] == "4"
    assert app_module.model_state["model"] is new_model
    assert app_module.model_state["version"] == "4"


def test_rollback_model_validates_before_mutating_alias(client):
    test_client, _, _ = client
    mock_client = MagicMock()
    mock_client.get_model_version.side_effect = RuntimeError("not found")

    with patch("src.app.MlflowClient", return_value=mock_client):
        resp = test_client.post("/rollback-model", json={"target_version": "999"})

    assert resp.status_code == 404
    mock_client.set_registered_model_alias.assert_not_called()


def test_rollback_model_succeeds_and_updates_watermark(client):
    test_client, mock_model, session_local = client
    mock_model.predict_proba.return_value = np.array([[0.50, 0.50]])
    test_client.post("/predict", json=SAMPLE_PAYLOAD)

    restored_model = MagicMock()
    mock_client = MagicMock()
    mock_client.get_model_version.return_value = SimpleNamespace(version="2")

    with (
        patch("src.app.MlflowClient", return_value=mock_client),
        patch("src.app.mlflow.sklearn.load_model", return_value=restored_model),
    ):
        resp = test_client.post("/rollback-model", json={"target_version": "2"})

    assert resp.status_code == 200
    assert resp.json()["active_champion_version"] == "2"
    mock_client.set_registered_model_alias.assert_called_once()

    with session_local() as db:
        state = db.get(PipelineState, 1)
        assert state.last_promoted_log_id == 1
        assert state.active_champion_version == "2"


def test_metrics_summary_and_models_endpoints(client):
    test_client, mock_model, _ = client
    mock_model.predict_proba.return_value = np.array([[0.45, 0.55]])
    pred = test_client.post("/predict", json=SAMPLE_PAYLOAD).json()
    test_client.post(f"/review/{pred['log_id']}", json={"human_label": 1})

    summary = test_client.get("/metrics/summary").json()
    assert summary["total_predictions"] == 1
    assert summary["labeled_count"] == 1
    assert summary["live_hitl_accuracy"] == 1.0

    mock_client = MagicMock()
    mock_client.get_registered_model.return_value = SimpleNamespace(
        aliases={"champion": "2", "challenger": "3"}
    )
    mock_client.search_model_versions.return_value = [
        SimpleNamespace(version="2", status="READY", run_id="r2"),
        SimpleNamespace(version="3", status="READY", run_id="r3"),
    ]
    mock_client.get_run.return_value = SimpleNamespace(
        data=SimpleNamespace(metrics={"roc_auc": 0.84}, params={"model_type": "XGBClassifier"})
    )

    with patch("src.app.MlflowClient", return_value=mock_client):
        models_resp = test_client.get("/models")
    assert models_resp.status_code == 200
    assert models_resp.json()["champion_version"] == "2"
    assert len(models_resp.json()["versions"]) == 2


def test_models_returns_empty_when_unregistered(client):
    from mlflow.exceptions import MlflowException

    test_client, _, _ = client
    mock_client = MagicMock()
    mock_client.get_registered_model.side_effect = MlflowException("RESOURCE_DOES_NOT_EXIST: missing")

    with patch("src.app.MlflowClient", return_value=mock_client):
        resp = test_client.get("/models")

    assert resp.status_code == 200
    assert resp.json()["versions"] == []
    assert resp.json()["champion_version"] is None


def test_drift_status_and_check_endpoints(client):
    test_client, _, _ = client
    status_before = test_client.get("/drift/status")
    assert status_before.status_code == 200
    assert status_before.json()["watermark"]["last_promoted_log_id"] == 0

    fake_report = SimpleNamespace(
        to_dict=lambda: {
            "drifted": True,
            "data_drifted": True,
            "concept_drifted": False,
            "trigger_reason": "data_drift",
            "drift_share": 0.75,
            "sample_count": 100,
        }
    )
    with patch("src.app.evaluate_drift", return_value=fake_report):
        check_resp = test_client.post("/drift/check", json={"ignore_watermark": True})

    assert check_resp.status_code == 200
    assert check_resp.json()["drifted"] is True
    assert check_resp.json()["trigger_reason"] == "data_drift"
