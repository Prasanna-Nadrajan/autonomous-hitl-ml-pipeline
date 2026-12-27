import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "telco_churn.csv"
REFERENCE_DATA_PATH = DATA_DIR / "raw" / "reference_data.csv"

POSTGRES_USER = os.getenv("POSTGRES_USER", "mlops")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "mlops_pass")
POSTGRES_DB = os.getenv("POSTGRES_DB", "mlops_db")
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432")

DATABASE_URL = (
    f"postgresql://{POSTGRES_USER}:{POSTGRES_PASSWORD}"
    f"@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
)

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = "telco-churn-classifier"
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
TARGET_COL = "Churn"

# HITL & Champion/Challenger Gate Thresholds
UNCERTAINTY_LOW = 0.35
UNCERTAINTY_HIGH = 0.65
MIN_ROC_AUC = 0.78
MAX_ALLOWED_DROP = 0.005
ALERT_WEBHOOK_URL = os.getenv("ALERT_WEBHOOK_URL", "")
