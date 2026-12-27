import os
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import create_engine, text
from xgboost import XGBClassifier

import src.config as cfg
from src.config import (
    CATEGORICAL_FEATURES,
    DATA_DIR,
    DATABASE_URL,
    MLFLOW_TRACKING_URI,
    MODEL_NAME,
    NUMERIC_FEATURES,
    RAW_DATA_PATH,
)

MLFLOW_EXPERIMENT_NAME = getattr(cfg, "MLFLOW_EXPERIMENT_NAME", "telco-churn-prediction")
TARGET_COLUMN = getattr(cfg, "TARGET_COLUMN", "Churn")

DATASET_URL = "/".join([
    "https:/",
    "https://githubusercontent.com",
    "IBM",
    "telco-customer-churn-on-icp4d",
    "master",
    "data",
    "Telco-Customer-Churn.csv",
])

REFERENCE_PATH = DATA_DIR / "raw" / "reference_data.csv"
FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def validate_training_data(df: pd.DataFrame) -> None:
    """Data validation gate: blocks corrupted or empty training batches."""
    if df.empty or len(df) < 100:
        raise ValueError(f"Training dataset too small ({len(df)} rows). Aborting training.")
    missing_cols = set(FEATURE_COLS + [TARGET_COLUMN]) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    if df[FEATURE_COLS + [TARGET_COLUMN]].isna().any().any():
        raise ValueError("NaN values detected after cleaning. Aborting training.")
    if not set(df[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError(f"Invalid target labels found: {df[TARGET_COLUMN].unique()}")


def fetch_human_verified_data() -> pd.DataFrame:
    """Pulls HITL human-verified rows from PostgreSQL inference_logs."""
    try:
        engine = create_engine(DATABASE_URL)
        quoted_cols = ", ".join(f'"{c}"' for c in FEATURE_COLS)
        query = text(f"""
            SELECT {quoted_cols}, human_label AS "{TARGET_COLUMN}"
            FROM inference_logs
            WHERE human_label IS NOT NULL
        """)
        df_hitl = pd.read_sql(query, engine)
        if not df_hitl.empty:
            print(f"Loaded {len(df_hitl)} human-verified HITL rows from PostgreSQL.")
        return df_hitl
    except Exception as exc:
        print(f"Warning: Could not fetch HITL rows from Postgres ({exc}). Proceeding with base dataset.")
        return pd.DataFrame(columns=FEATURE_COLS + [TARGET_COLUMN])


def load_and_prepare_data(include_hitl: bool = True) -> pd.DataFrame:
    """Loads baseline Telco dataset and merges human-verified feedback rows."""
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not RAW_DATA_PATH.exists():
        print(f"Downloading Telco Churn dataset to {RAW_DATA_PATH}...")
        raw_df = pd.read_csv(DATASET_URL)
        raw_df.to_csv(RAW_DATA_PATH, index=False)
    else:
        raw_df = pd.read_csv(RAW_DATA_PATH)

    raw_df["TotalCharges"] = pd.to_numeric(raw_df["TotalCharges"], errors="coerce")
    raw_df = raw_df.dropna(subset=["TotalCharges"]).copy()
    raw_df[TARGET_COLUMN] = (raw_df[TARGET_COLUMN].astype(str).str.strip() == "Yes").astype(int)

    base_df = raw_df[FEATURE_COLS + [TARGET_COLUMN]].copy()

    if include_hitl:
        hitl_df = fetch_human_verified_data()
        if not hitl_df.empty:
            # Upweight verified recent feedback (2x) so the model adapts faster to recent shifts
            combined_df = pd.concat([base_df, hitl_df, hitl_df], ignore_index=True)
            validate_training_data(combined_df)
            return combined_df

    validate_training_data(base_df)
    return base_df


def get_champion_roc_auc(client: MlflowClient) -> float | None:
    """Fetches the current @champion model's ROC-AUC from MLflow, or None if no champion exists."""
    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
        run = client.get_run(mv.run_id)
        return float(run.data.metrics.get("roc_auc", 0.0))
    except Exception:
        return None


def promote_model_version(version: str, update_reference: bool = True) -> None:
    """Moves @champion alias to `version` and resets reference_data.csv baseline."""
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="champion",
        version=str(version),
    )
    print(f"Model '{MODEL_NAME}' v{version} promoted to @champion.")

    if update_reference:
        latest_df = load_and_prepare_data(include_hitl=True)
        REFERENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
        latest_df[FEATURE_COLS].to_csv(REFERENCE_PATH, index=False)
        print(f"Updated drift reference baseline at {REFERENCE_PATH} ({len(latest_df)} rows).")


def train_and_evaluate(
    auto_promote: bool = True,
    min_roc_auc: float = 0.78,
    max_regression_tolerance: float = 0.005,
) -> dict:
    """
    Trains an XGBoost pipeline, registers it as @challenger, and runs a
    Champion-vs-Challenger quality gate.
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)

    df = load_and_prepare_data(include_hitl=True)
    X = df[FEATURE_COLS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=150,
                    max_depth=4,
                    learning_rate=0.08,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    eval_metric="logloss",
                    random_state=42,
                ),
            ),
        ]
    )

    with mlflow.start_run(run_name="xgboost-retrain") as run:
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "f1_score": float(f1_score(y_test, y_pred)),
            "roc_auc": float(roc_auc_score(y_test, y_proba)),
        }

        mlflow.log_params(
            {
                "model_type": "XGBClassifier",
                "n_estimators": 150,
                "max_depth": 4,
                "learning_rate": 0.08,
                "training_rows": len(df),
            }
        )
        mlflow.log_metrics(metrics)

        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            registered_model_name=MODEL_NAME,
            input_example=X_train.iloc[:3],
            skops_trusted_types=[
                "xgboost.core.Booster",
                "xgboost.sklearn.XGBClassifier",
            ],
        )

        new_version = str(model_info.registered_model_version)
        client.set_registered_model_alias(
            name=MODEL_NAME,
            alias="challenger",
            version=new_version,
        )

        champion_auc = get_champion_roc_auc(client)
        passes_gate = metrics["roc_auc"] >= min_roc_auc and (
            champion_auc is None or metrics["roc_auc"] >= (champion_auc - max_regression_tolerance)
        )

        print(f"Run ID: {run.info.run_id} | Version: v{new_version} (@challenger)")
        print(f"Challenger Metrics: {metrics}")
        print(f"Current @champion ROC-AUC: {champion_auc} | Passes Quality Gate: {passes_gate}")

        if auto_promote and passes_gate:
            promote_model_version(new_version, update_reference=True)
        elif not REFERENCE_PATH.exists():
            REFERENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
            X[FEATURE_COLS].to_csv(REFERENCE_PATH, index=False)

        return {
            "run_id": run.info.run_id,
            "version": new_version,
            "metrics": metrics,
            "champion_roc_auc": champion_auc,
            "passes_gate": passes_gate,
        }


if __name__ == "__main__":
    train_and_evaluate(auto_promote=True)
