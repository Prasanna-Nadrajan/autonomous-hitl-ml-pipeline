import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "telco_churn.csv"
REFERENCE_DATA_PATH = DATA_DIR / "raw" / "reference_data.csv"
INCOMING_DATA_DIR = DATA_DIR / "incoming"
DRIFT_REPORTS_DIR = DATA_DIR / "reports"

POSTGRES_USER = os.getenv("POSTGRES_USER", "mlops")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "mlops_pass")
POSTGRES_DB = os.getenv("POSTGRES_DB", "mlops_db")
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432")

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    (
        f"postgresql+psycopg://{POSTGRES_USER}:{POSTGRES_PASSWORD}"
        f"@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
    ),
)

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8001").rstrip("/")

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "telco-churn-prediction")
MLFLOW_S3_ENDPOINT_URL = os.getenv("MLFLOW_S3_ENDPOINT_URL", "http://localhost:9000")
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID", "minioadmin")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "minioadmin")

# Ensure boto3 / MLflow always find MinIO S3 credentials both locally and in Docker
os.environ.setdefault("MLFLOW_S3_ENDPOINT_URL", MLFLOW_S3_ENDPOINT_URL)
os.environ.setdefault("AWS_ACCESS_KEY_ID", AWS_ACCESS_KEY_ID)
os.environ.setdefault("AWS_SECRET_ACCESS_KEY", AWS_SECRET_ACCESS_KEY)

MODEL_NAME = os.getenv("MODEL_NAME", "telco-churn-classifier")
CHAMPION_ALIAS = "champion"
CHALLENGER_ALIAS = "challenger"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "PaperlessBilling",
    "TechSupport",
]
FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL = "Churn"
TARGET_COLUMN = TARGET_COL

CONTRACT_TYPES = ("Month-to-month", "One year", "Two year")
INTERNET_SERVICES = ("DSL", "Fiber optic", "No")
PAYMENT_METHODS = (
    "Bank transfer (automatic)",
    "Credit card (automatic)",
    "Electronic check",
    "Mailed check",
)
PAPERLESS_BILLING_OPTIONS = ("No", "Yes")
TECH_SUPPORT_OPTIONS = ("No", "No internet service", "Yes")

# HITL, Drift & Champion/Challenger Gate Thresholds
UNCERTAINTY_LOW = float(os.getenv("UNCERTAINTY_LOW", "0.35"))
UNCERTAINTY_HIGH = float(os.getenv("UNCERTAINTY_HIGH", "0.65"))
MIN_ROC_AUC = float(os.getenv("MIN_ROC_AUC", "0.78"))
MAX_ALLOWED_DROP = float(os.getenv("MAX_ALLOWED_DROP", "0.005"))
HITL_SAMPLE_WEIGHT = float(os.getenv("HITL_SAMPLE_WEIGHT", "2.0"))

DRIFT_WINDOW_SIZE = int(os.getenv("DRIFT_WINDOW_SIZE", "200"))
DRIFT_MIN_SAMPLES = int(os.getenv("DRIFT_MIN_SAMPLES", "50"))
DRIFT_SHARE_THRESHOLD = float(os.getenv("DRIFT_SHARE_THRESHOLD", "0.5"))
CONCEPT_DRIFT_MIN_LABELS = int(os.getenv("CONCEPT_DRIFT_MIN_LABELS", "20"))
CONCEPT_DRIFT_MIN_ACCURACY = float(os.getenv("CONCEPT_DRIFT_MIN_ACCURACY", "0.72"))

ALERT_WEBHOOK_URL = os.getenv("ALERT_WEBHOOK_URL", "")
