from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy.orm import Session
from xgboost import XGBClassifier

from src.config import (
    CATEGORICAL_FEATURES,
    CHALLENGER_ALIAS,
    CHAMPION_ALIAS,
    FEATURE_COLS,
    HITL_SAMPLE_WEIGHT,
    INCOMING_DATA_DIR,
    MAX_ALLOWED_DROP,
    MIN_ROC_AUC,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_NAME,
    NUMERIC_FEATURES,
    RAW_DATA_PATH,
    REFERENCE_DATA_PATH,
    TARGET_COLUMN,
)
from src.db import (
    InferenceLog,
    ModelPromotionLog,
    init_db,
    session_scope,
    update_promotion_watermark,
)

DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/"
    "telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
)

SAMPLE_WEIGHT_COL = "sample_weight"


def _normalize_target_series(series: pd.Series) -> pd.Series:
    """Normalizes binary target values ('Yes'/'No', '1'/'0', ints) into 0/1 integers."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(int)
    mapping = {"yes": 1, "no": 0, "1": 1, "0": 0, "true": 1, "false": 0}
    normalized = series.astype(str).str.strip().str.lower().map(mapping)
    if normalized.isna().any():
        bad_vals = series[normalized.isna()].unique().tolist()
        raise ValueError(f"Invalid target labels found: {bad_vals}")
    return normalized.astype(int)


def validate_training_data(df: pd.DataFrame) -> None:
    """Data validation gate: blocks corrupted, NaN-containing, or undersized training batches."""
    if df.empty or len(df) < 100:
        raise ValueError(f"Training dataset too small ({len(df)} rows). Aborting training.")
    missing_cols = set(FEATURE_COLS + [TARGET_COLUMN]) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    if df[FEATURE_COLS + [TARGET_COLUMN]].isna().any().any():
        raise ValueError("NaN values detected after cleaning. Aborting training.")
    if not set(df[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError(f"Invalid target labels found: {df[TARGET_COLUMN].unique()}")
    if SAMPLE_WEIGHT_COL in df.columns and (df[SAMPLE_WEIGHT_COL] <= 0).any():
        raise ValueError("Sample weights must be strictly positive.")


def fetch_human_verified_data(db: Session | None = None) -> pd.DataFrame:
    """Pulls HITL human-verified rows from PostgreSQL inference_logs without creating leaked pools."""
    columns = FEATURE_COLS + [TARGET_COLUMN]

    def _query(session: Session) -> pd.DataFrame:
        rows = (
            session.query(InferenceLog)
            .filter(InferenceLog.human_label.is_not(None))
            .order_by(InferenceLog.id.asc())
            .all()
        )
        if not rows:
            return pd.DataFrame(columns=columns)
        records = []
        for row in rows:
            rec = {col: getattr(row, col) for col in FEATURE_COLS}
            rec[TARGET_COLUMN] = int(row.human_label)
            records.append(rec)
        df_hitl = pd.DataFrame(records, columns=columns)
        print(f"Loaded {len(df_hitl)} human-verified HITL rows from PostgreSQL.")
        return df_hitl

    try:
        if db is not None:
            return _query(db)
        with session_scope() as session:
            return _query(session)
    except Exception as exc:
        print(f"Warning: Could not fetch HITL rows from Postgres ({exc}). Proceeding with base dataset.")
        return pd.DataFrame(columns=columns)


def load_incoming_labeled_data(incoming_dir: Path = INCOMING_DATA_DIR) -> pd.DataFrame:
    """Loads optional labeled CSV batches placed into data/incoming/."""
    columns = FEATURE_COLS + [TARGET_COLUMN]
    if not incoming_dir.exists():
        return pd.DataFrame(columns=columns)

    frames: list[pd.DataFrame] = []
    for csv_path in sorted(incoming_dir.glob("*.csv")):
        try:
            df = pd.read_csv(csv_path)
            if not set(columns).issubset(df.columns):
                print(f"Skipping incoming file {csv_path.name}: missing required columns.")
                continue
            df = df[columns].copy()
            df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
            df = df.dropna(subset=FEATURE_COLS + [TARGET_COLUMN])
            if df.empty:
                continue
            df[TARGET_COLUMN] = _normalize_target_series(df[TARGET_COLUMN])
            frames.append(df)
        except Exception as exc:
            print(f"Warning: Failed reading incoming CSV {csv_path.name}: {exc}")

    if not frames:
        return pd.DataFrame(columns=columns)
    combined = pd.concat(frames, ignore_index=True)
    print(f"Loaded {len(combined)} labeled rows from {incoming_dir}.")
    return combined


def load_and_prepare_data(
    include_hitl: bool = True,
    hitl_weight: float = HITL_SAMPLE_WEIGHT,
    db: Session | None = None,
) -> pd.DataFrame:
    """
    Loads baseline Telco dataset and merges human-verified feedback rows using sample weights
    (instead of pre-split duplication) to prevent train/test data leakage.
    """
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not RAW_DATA_PATH.exists():
        print(f"Downloading Telco Churn dataset to {RAW_DATA_PATH}...")
        raw_df = pd.read_csv(DATASET_URL)
        raw_df.to_csv(RAW_DATA_PATH, index=False)
    else:
        raw_df = pd.read_csv(RAW_DATA_PATH)

    raw_df["TotalCharges"] = pd.to_numeric(raw_df["TotalCharges"], errors="coerce")
    raw_df = raw_df.dropna(subset=["TotalCharges"]).copy()
    raw_df[TARGET_COLUMN] = _normalize_target_series(raw_df[TARGET_COLUMN])

    base_df = raw_df[FEATURE_COLS + [TARGET_COLUMN]].copy()
    base_df[SAMPLE_WEIGHT_COL] = 1.0

    frames = [base_df]
    if include_hitl:
        hitl_df = fetch_human_verified_data(db=db)
        if not hitl_df.empty:
            hitl_df = hitl_df.copy()
            hitl_df[SAMPLE_WEIGHT_COL] = float(hitl_weight)
            frames.append(hitl_df)

        incoming_df = load_incoming_labeled_data()
        if not incoming_df.empty:
            incoming_df = incoming_df.copy()
            incoming_df[SAMPLE_WEIGHT_COL] = float(hitl_weight)
            frames.append(incoming_df)

    combined_df = pd.concat(frames, ignore_index=True) if len(frames) > 1 else base_df
    validate_training_data(combined_df)
    return combined_df


def evaluate_predictions(y_true: pd.Series, y_pred: Any, y_proba: Any) -> dict[str, float]:
    """Computes classification and calibration metrics on an evaluation split."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "brier_score": float(brier_score_loss(y_true, y_proba)),
    }


def get_champion_info(client: MlflowClient) -> tuple[str | None, float | None]:
    """Returns (version, logged_roc_auc) for the current @champion, or (None, None)."""
    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
        run = client.get_run(mv.run_id)
        auc = run.data.metrics.get("roc_auc")
        return str(mv.version), float(auc) if auc is not None else None
    except Exception:
        return None, None


def evaluate_champion_on_split(
    client: MlflowClient,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[str | None, float | None, dict[str, float] | None]:
    """
    Evaluates the live @champion pipeline on the exact same held-out test set as @challenger.
    Falls back to the historical logged ROC-AUC if loading the model artifact fails.
    """
    version, logged_auc = get_champion_info(client)
    if version is None:
        return None, None, None

    try:
        champion_model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{CHAMPION_ALIAS}")
        y_pred = champion_model.predict(X_test)
        y_proba = champion_model.predict_proba(X_test)[:, 1]
        metrics = evaluate_predictions(y_test, y_pred, y_proba)
        return version, metrics["roc_auc"], metrics
    except Exception as exc:
        print(f"Warning: Could not evaluate live @champion v{version} on current split ({exc}).")
        return version, logged_auc, None


def promote_model_version(
    version: str,
    update_reference: bool = True,
    challenger_roc_auc: float | None = None,
    champion_roc_auc: float | None = None,
    trigger_source: str = "manual",
    reviewer_notes: str | None = None,
    db: Session | None = None,
) -> None:
    """Moves @champion alias to `version`, logs promotion telemetry, and updates drift baseline."""
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    previous_version, _ = get_champion_info(client)

    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias=CHAMPION_ALIAS,
        version=str(version),
    )
    print(f"Model '{MODEL_NAME}' v{version} promoted to @{CHAMPION_ALIAS}.")

    delta = (
        round(challenger_roc_auc - champion_roc_auc, 6)
        if challenger_roc_auc is not None and champion_roc_auc is not None
        else None
    )

    def _record_promotion(session: Session) -> None:
        promo = ModelPromotionLog(
            model_name=MODEL_NAME,
            model_version=str(version),
            previous_version=previous_version,
            challenger_roc_auc=challenger_roc_auc,
            champion_roc_auc=champion_roc_auc,
            roc_auc_delta=delta,
            trigger_source=trigger_source,
            reviewer_notes=reviewer_notes,
        )
        session.add(promo)
        update_promotion_watermark(session, model_version=str(version))

    try:
        if db is not None:
            _record_promotion(db)
        else:
            init_db()
            with session_scope() as session:
                _record_promotion(session)
    except Exception as exc:
        print(f"Warning: Could not record promotion telemetry in Postgres ({exc}).")

    if update_reference:
        latest_df = load_and_prepare_data(include_hitl=True, db=db)
        REFERENCE_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        latest_df[FEATURE_COLS].to_csv(REFERENCE_DATA_PATH, index=False)
        print(f"Updated drift reference baseline at {REFERENCE_DATA_PATH} ({len(latest_df)} rows).")


def build_training_pipeline() -> Pipeline:
    """Constructs the preprocessing + XGBoost classification pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline(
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


def passes_quality_gate(
    challenger_roc_auc: float,
    champion_roc_auc: float | None,
    min_roc_auc: float = MIN_ROC_AUC,
    max_regression_tolerance: float = MAX_ALLOWED_DROP,
) -> bool:
    """Verifies absolute floor and non-regression against the active @champion."""
    if challenger_roc_auc < min_roc_auc:
        return False
    if champion_roc_auc is not None and challenger_roc_auc < (champion_roc_auc - max_regression_tolerance):
        return False
    return True


def train_and_evaluate(
    auto_promote: bool = True,
    min_roc_auc: float = MIN_ROC_AUC,
    max_regression_tolerance: float = MAX_ALLOWED_DROP,
    trigger_source: str = "manual",
    db: Session | None = None,
) -> dict[str, Any]:
    """
    Trains an XGBoost pipeline with leak-free HITL sample weighting, registers it as @challenger,
    and runs an apples-to-apples Champion-vs-Challenger quality gate on the same test split.
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)

    df = load_and_prepare_data(include_hitl=True, db=db)
    X = df[FEATURE_COLS]
    y = df[TARGET_COLUMN]
    weights = df[SAMPLE_WEIGHT_COL]
    hitl_rows_used = int((weights > 1.0).sum())

    X_train, X_test, y_train, y_test, w_train, _ = train_test_split(
        X, y, weights, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_training_pipeline()

    with mlflow.start_run(run_name="xgboost-retrain") as run:
        pipeline.fit(X_train, y_train, classifier__sample_weight=w_train.to_numpy())

        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        metrics = evaluate_predictions(y_test, y_pred, y_proba)

        champion_version, champion_auc, champion_metrics = evaluate_champion_on_split(
            client, X_test, y_test
        )

        logged_metrics = dict(metrics)
        logged_metrics["hitl_rows_used"] = float(hitl_rows_used)
        if champion_auc is not None:
            logged_metrics["champion_roc_auc"] = champion_auc
            logged_metrics["roc_auc_delta"] = metrics["roc_auc"] - champion_auc

        mlflow.log_params(
            {
                "model_type": "XGBClassifier",
                "n_estimators": 150,
                "max_depth": 4,
                "learning_rate": 0.08,
                "training_rows": len(df),
                "train_split_rows": len(X_train),
                "test_split_rows": len(X_test),
                "hitl_rows_used": hitl_rows_used,
                "hitl_sample_weight": HITL_SAMPLE_WEIGHT,
                "trigger_source": trigger_source,
            }
        )
        mlflow.log_metrics(logged_metrics)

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
            alias=CHALLENGER_ALIAS,
            version=new_version,
        )

        passes_gate = passes_quality_gate(
            challenger_roc_auc=metrics["roc_auc"],
            champion_roc_auc=champion_auc,
            min_roc_auc=min_roc_auc,
            max_regression_tolerance=max_regression_tolerance,
        )

        print(f"Run ID: {run.info.run_id} | Version: v{new_version} (@{CHALLENGER_ALIAS})")
        print(f"Challenger Metrics: {metrics}")
        print(
            f"Current @{CHAMPION_ALIAS} (v{champion_version}) ROC-AUC on shared test split: "
            f"{champion_auc} | Passes Quality Gate: {passes_gate}"
        )

        if auto_promote and passes_gate:
            promote_model_version(
                version=new_version,
                update_reference=True,
                challenger_roc_auc=metrics["roc_auc"],
                champion_roc_auc=champion_auc,
                trigger_source=trigger_source,
                db=db,
            )
        elif not REFERENCE_DATA_PATH.exists():
            REFERENCE_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
            X[FEATURE_COLS].to_csv(REFERENCE_DATA_PATH, index=False)

        return {
            "run_id": run.info.run_id,
            "version": new_version,
            "metrics": metrics,
            "champion_version": champion_version,
            "champion_roc_auc": champion_auc,
            "champion_metrics": champion_metrics,
            "hitl_rows_used": hitl_rows_used,
            "passes_gate": passes_gate,
        }


if __name__ == "__main__":
    train_and_evaluate(auto_promote=True)
