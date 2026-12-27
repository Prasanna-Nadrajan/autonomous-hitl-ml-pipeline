import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.config import FEATURE_COLS
from src.db import DriftCheckLog, InferenceLog, init_db, update_promotion_watermark
from src.drift import evaluate_drift, parse_evidently_snapshot


@pytest.fixture()
def db_session():
    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(test_engine)
    session_local = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    with session_local() as db:
        yield db


def _build_reference_csv(tmp_path) -> str:
    rows = []
    for i in range(120):
        rows.append(
            {
                "tenure": 12 + (i % 48),
                "MonthlyCharges": 30.0 + (i % 40),
                "TotalCharges": float((12 + (i % 48)) * (30.0 + (i % 40))),
                "Contract": ["Month-to-month", "One year", "Two year"][i % 3],
                "InternetService": ["DSL", "Fiber optic", "No"][i % 3],
                "PaymentMethod": [
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                    "Electronic check",
                    "Mailed check",
                ][i % 4],
                "PaperlessBilling": ["Yes", "No"][i % 2],
                "TechSupport": ["No", "Yes", "No internet service"][i % 3],
            }
        )
    path = tmp_path / "reference.csv"
    pd.DataFrame(rows)[FEATURE_COLS].to_csv(path, index=False)
    return path


def _seed_drifted_logs(db, count: int = 60) -> None:
    for i in range(count):
        db.add(
            InferenceLog(
                tenure=1 + (i % 3),
                MonthlyCharges=125.0 + (i % 10),
                TotalCharges=200.0 + (i * 5.0),
                Contract="Month-to-month",
                InternetService="Fiber optic",
                PaymentMethod="Electronic check",
                PaperlessBilling="Yes",
                TechSupport="No",
                prediction=1,
                churn_probability=0.85,
                model_version="1",
                needs_review=False,
            )
        )
    db.commit()


def test_parse_evidently_snapshot_uses_tests_and_fallback():
    snapshot_dict = {
        "metrics": [
            {
                "id": "m_count",
                "config": {"type": "evidently:metric_v2:DriftedColumnsCount"},
                "value": {"count": 2.0, "share": 0.5},
            },
            {
                "id": "m_col1",
                "config": {
                    "type": "evidently:metric_v2:ValueDrift",
                    "column": "MonthlyCharges",
                    "method": "Wasserstein distance (normed)",
                    "threshold": 0.1,
                },
                "value": 1.25,
            },
            {
                "id": "m_col2",
                "config": {
                    "type": "evidently:metric_v2:ValueDrift",
                    "column": "tenure",
                    "method": "K-S p_value",
                    "threshold": 0.05,
                },
                "value": 0.01,
            },
        ],
        "tests": [
            {
                "metric_config": {"metric_id": "m_col1"},
                "status": "FAIL",
            }
        ],
    }
    data_drifted, share, count, drifted_cols, details = parse_evidently_snapshot(snapshot_dict, 0.5)
    assert data_drifted is True
    assert share == 0.5
    assert count == 2
    assert drifted_cols == ["MonthlyCharges", "tenure"]
    assert len(details) == 2


def test_evaluate_drift_respects_watermark_to_prevent_retraining_loop(db_session, tmp_path):
    ref_path = _build_reference_csv(tmp_path)
    _seed_drifted_logs(db_session, count=60)

    first_report = evaluate_drift(
        window_size=200,
        min_samples=50,
        drift_share_threshold=0.5,
        respect_watermark=True,
        persist=True,
        db=db_session,
        reference_path=ref_path,
    )
    assert first_report.drifted is True
    assert first_report.data_drifted is True
    assert first_report.trigger_reason == "data_drift"
    assert first_report.sample_count == 60
    assert len(first_report.drifted_columns) >= 4

    # Simulate model promotion advancing watermark past all 60 old logs
    update_promotion_watermark(db_session, model_version="2")
    db_session.commit()

    post_promo_report = evaluate_drift(
        window_size=200,
        min_samples=50,
        drift_share_threshold=0.5,
        respect_watermark=True,
        persist=True,
        db=db_session,
        reference_path=ref_path,
    )
    assert post_promo_report.drifted is False
    assert post_promo_report.trigger_reason == "insufficient_samples"
    assert post_promo_report.sample_count == 0

    # Manual inspection ignoring watermark still sees the 60 rows
    manual_report = evaluate_drift(
        window_size=200,
        min_samples=50,
        drift_share_threshold=0.5,
        respect_watermark=False,
        persist=False,
        db=db_session,
        reference_path=ref_path,
    )
    assert manual_report.drifted is True
    assert db_session.query(DriftCheckLog).count() == 2


def test_evaluate_drift_detects_concept_drift_from_hitl_labels(db_session, tmp_path):
    ref_path = _build_reference_csv(tmp_path)
    for i in range(25):
        db_session.add(
            InferenceLog(
                tenure=24,
                MonthlyCharges=55.0,
                TotalCharges=1320.0,
                Contract="One year",
                InternetService="DSL",
                PaymentMethod="Mailed check",
                PaperlessBilling="No",
                TechSupport="Yes",
                prediction=0,
                human_label=1 if i < 20 else 0,  # 20% accuracy (< 72% threshold)
                churn_probability=0.45,
                model_version="1",
                needs_review=False,
            )
        )
    db_session.commit()

    report = evaluate_drift(
        window_size=200,
        min_samples=50,
        drift_share_threshold=0.5,
        respect_watermark=True,
        persist=True,
        db=db_session,
        reference_path=ref_path,
    )
    assert report.data_drifted is False
    assert report.concept_drifted is True
    assert report.drifted is True
    assert report.trigger_reason == "concept_drift"
    assert report.hitl_sample_count == 25
    assert report.hitl_accuracy == 0.2
