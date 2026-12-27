from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import src.train as train_module
from src.config import FEATURE_COLS, TARGET_COLUMN
from src.db import InferenceLog, ModelPromotionLog, PipelineState, init_db


def _make_sample_df(n_rows: int = 120, base_charge: float = 50.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tenure": [10 + (i % 30) for i in range(n_rows)],
            "MonthlyCharges": [base_charge + (i % 20) for i in range(n_rows)],
            "TotalCharges": [500.0 + i for i in range(n_rows)],
            "Contract": ["Month-to-month", "One year", "Two year"] * (n_rows // 3),
            "InternetService": ["Fiber optic", "DSL", "No"] * (n_rows // 3),
            "PaymentMethod": ["Electronic check", "Mailed check"] * (n_rows // 2),
            "PaperlessBilling": ["Yes", "No"] * (n_rows // 2),
            "TechSupport": ["No", "Yes", "No internet service"] * (n_rows // 3),
            TARGET_COLUMN: [0, 1] * (n_rows // 2),
        }
    )


def test_dataset_url_is_valid_raw_github_url():
    assert train_module.DATASET_URL.startswith("https://raw.githubusercontent.com/")
    assert "https://https://" not in train_module.DATASET_URL


def test_validate_training_data_passes_valid_df():
    df = _make_sample_df(120)
    train_module.validate_training_data(df)


def test_validate_training_data_blocks_nans_and_small_batches():
    small_df = pd.DataFrame({"tenure": list(range(2)), "Churn": list(range(2))})
    with pytest.raises(ValueError, match="too small"):
        train_module.validate_training_data(small_df)

    nan_df = _make_sample_df(120)
    nan_df["MonthlyCharges"] = None
    with pytest.raises(ValueError, match="NaN"):
        train_module.validate_training_data(nan_df)


def test_load_and_prepare_data_uses_sample_weights_without_leakage(tmp_path):
    raw_csv = tmp_path / "telco_churn.csv"
    base_df = _make_sample_df(120, base_charge=40.0)
    base_df[TARGET_COLUMN] = base_df[TARGET_COLUMN].map({0: "No", 1: "Yes"})
    base_df.to_csv(raw_csv, index=False)

    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(test_engine)
    session_local = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    with session_local() as db:
        for i in range(10):
            db.add(
                InferenceLog(
                    tenure=3,
                    MonthlyCharges=999.0 + i,  # unique marker
                    TotalCharges=1000.0 + i,
                    Contract="Month-to-month",
                    InternetService="Fiber optic",
                    PaymentMethod="Electronic check",
                    PaperlessBilling="Yes",
                    TechSupport="No",
                    prediction=1,
                    churn_probability=0.52,
                    human_label=i % 2,
                    needs_review=False,
                )
            )
        db.commit()

        with patch.object(train_module, "RAW_DATA_PATH", raw_csv):
            combined = train_module.load_and_prepare_data(
                include_hitl=True,
                hitl_weight=2.0,
                db=db,
            )

    assert len(combined) == 130  # No row duplication!
    hitl_rows = combined[combined["MonthlyCharges"] >= 999.0]
    assert len(hitl_rows) == 10
    assert (hitl_rows[train_module.SAMPLE_WEIGHT_COL] == 2.0).all()

    X_train, X_test, _, _ = train_test_split(
        combined[FEATURE_COLS],
        combined[TARGET_COLUMN],
        test_size=0.2,
        random_state=42,
        stratify=combined[TARGET_COLUMN],
    )
    train_markers = set(X_train[X_train["MonthlyCharges"] >= 999.0]["MonthlyCharges"])
    test_markers = set(X_test[X_test["MonthlyCharges"] >= 999.0]["MonthlyCharges"])
    assert train_markers.isdisjoint(test_markers)


def test_passes_quality_gate_logic():
    assert train_module.passes_quality_gate(0.84, 0.83) is True
    assert train_module.passes_quality_gate(0.826, 0.83, max_regression_tolerance=0.005) is True
    assert train_module.passes_quality_gate(0.82, 0.83, max_regression_tolerance=0.005) is False
    assert train_module.passes_quality_gate(0.75, None, min_roc_auc=0.78) is False


def test_train_and_evaluate_compares_live_champion_and_promotes(tmp_path):
    raw_csv = tmp_path / "telco_churn.csv"
    ref_csv = tmp_path / "reference_data.csv"
    base_df = _make_sample_df(150, base_charge=40.0)
    # Create clean signal so XGBoost beats 0.78 ROC-AUC
    base_df.loc[base_df[TARGET_COLUMN] == 1, "MonthlyCharges"] += 45.0
    base_df.loc[base_df[TARGET_COLUMN] == 1, "tenure"] = 2
    base_df[TARGET_COLUMN] = base_df[TARGET_COLUMN].map({0: "No", 1: "Yes"})
    base_df.to_csv(raw_csv, index=False)

    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(test_engine)
    session_local = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    fake_champion = MagicMock()
    fake_champion.predict.side_effect = lambda df: np.zeros(len(df), dtype=int)
    fake_champion.predict_proba.side_effect = lambda df: np.tile([0.6, 0.4], (len(df), 1))

    mock_client = MagicMock()
    mock_client.get_model_version_by_alias.return_value = SimpleNamespace(version="1", run_id="r1")
    mock_client.get_run.return_value = SimpleNamespace(data=SimpleNamespace(metrics={"roc_auc": 0.5}))

    mock_run = MagicMock()
    mock_run.__enter__.return_value = SimpleNamespace(info=SimpleNamespace(run_id="run-123"))
    mock_run.__exit__.return_value = None

    with (
        session_local() as db,
        patch.object(train_module, "RAW_DATA_PATH", raw_csv),
        patch.object(train_module, "REFERENCE_DATA_PATH", ref_csv),
        patch.object(train_module, "INCOMING_DATA_DIR", tmp_path / "incoming"),
        patch("src.train.MlflowClient", return_value=mock_client),
        patch("src.train.mlflow.set_tracking_uri"),
        patch("src.train.mlflow.set_experiment"),
        patch("src.train.mlflow.start_run", return_value=mock_run),
        patch("src.train.mlflow.log_params"),
        patch("src.train.mlflow.log_metrics"),
        patch("src.train.mlflow.sklearn.log_model", return_value=SimpleNamespace(registered_model_version="2")),
        patch("src.train.mlflow.sklearn.load_model", return_value=fake_champion),
    ):
        db.add(
            InferenceLog(
                tenure=2,
                MonthlyCharges=90.0,
                TotalCharges=180.0,
                Contract="Month-to-month",
                InternetService="Fiber optic",
                PaymentMethod="Electronic check",
                PaperlessBilling="Yes",
                TechSupport="No",
                prediction=1,
                churn_probability=0.55,
                human_label=1,
                needs_review=False,
            )
        )
        db.commit()

        result = train_module.train_and_evaluate(auto_promote=True, db=db)

        assert result["version"] == "2"
        assert result["passes_gate"] is True
        assert result["champion_roc_auc"] == 0.5
        assert result["hitl_rows_used"] == 1
        assert ref_csv.exists()
        assert db.query(ModelPromotionLog).count() == 1
        assert db.get(PipelineState, 1).active_champion_version == "2"
