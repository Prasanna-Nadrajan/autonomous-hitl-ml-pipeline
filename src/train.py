import os
import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
from xgboost import XGBClassifier

from src.config import (
    RAW_DATA_PATH,
    DATA_DIR,
    MLFLOW_TRACKING_URI,
    MLFLOW_S3_ENDPOINT_URL,
    AWS_ACCESS_KEY_ID,
    AWS_SECRET_ACCESS_KEY,
    EXPERIMENT_NAME,
    MODEL_NAME,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    TARGET_COL,
)

# Configure S3/MinIO environment variables for boto3/MLflow artifact uploads
os.environ["MLFLOW_S3_ENDPOINT_URL"] = MLFLOW_S3_ENDPOINT_URL
os.environ["AWS_ACCESS_KEY_ID"] = AWS_ACCESS_KEY_ID
os.environ["AWS_SECRET_ACCESS_KEY"] = AWS_SECRET_ACCESS_KEY

DATASET_URL = "/".join([
    "https:/",
    "raw.githubusercontent.com",
    "IBM",
    "telco-customer-churn-on-icp4d",
    "master",
    "data",
    "Telco-Customer-Churn.csv",
])

def load_and_prepare_data() -> pd.DataFrame:
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not RAW_DATA_PATH.exists():
        print(f"Downloading Telco Churn dataset to {RAW_DATA_PATH}...")
        df = pd.read_csv(DATASET_URL)
        df.to_csv(RAW_DATA_PATH, index=False)
    else:
        df = pd.read_csv(RAW_DATA_PATH)

    # Clean TotalCharges (contains blank spaces for new customers)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COL]).copy()

    # Encode target binary (Yes -> 1, No -> 0)
    df[TARGET_COL] = (df[TARGET_COL] == "Yes").astype(int)

    # Keep only selected features + target
    selected_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COL]
    return df[selected_cols]


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    classifier = XGBClassifier(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="logloss",
    )

    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", classifier)])


def train_baseline(promote_to_champion: bool = True):
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_and_prepare_data()

    # Save reference dataset for future Evidently AI drift comparisons
    ref_path = DATA_DIR / "raw" / "reference_data.csv"
    df.to_csv(ref_path, index=False)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    with mlflow.start_run(run_name="baseline-xgboost") as run:
        pipeline = build_pipeline()
        pipeline.fit(X_train, y_train)

        preds = pipeline.predict(X_test)
        probs = pipeline.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, preds),
            "f1_score": f1_score(y_test, preds),
            "roc_auc": roc_auc_score(y_test, probs),
        }

        mlflow.log_params(pipeline.named_steps["classifier"].get_params())
        mlflow.log_metrics(metrics)

        # Log and register the full preprocessing + XGBoost pipeline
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

        print(f"Run ID: {run.info.run_id}")
        print(f"Metrics: {metrics}")

        if promote_to_champion:
            client = MlflowClient()
            latest_versions = client.search_model_versions(f"name='{MODEL_NAME}'")
            newest_version = max(latest_versions, key=lambda v: int(v.version)).version

            client.set_registered_model_alias(
                name=MODEL_NAME,
                alias="champion",
                version=newest_version,
            )
            print(f"Model '{MODEL_NAME}' v{newest_version} promoted to @champion.")


if __name__ == "__main__":
    train_baseline()
