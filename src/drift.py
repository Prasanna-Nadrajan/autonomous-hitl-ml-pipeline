import pandas as pd
from sqlalchemy import create_engine
from evidently import Report
from evidently.presets import DataDriftPreset

from src.config import (
    DATABASE_URL,
    DATA_DIR,
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
)

FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
REFERENCE_PATH = DATA_DIR / "raw" / "reference_data.csv"

def check_data_drift(window_size: int = 200, drift_share_threshold: float = 0.5) -> bool:
    """
    Compares recent inference logs against reference training data.
    Returns True if the share of drifted features meets or exceeds drift_share_threshold.
    """
    if not REFERENCE_PATH.exists():
        raise FileNotFoundError(f"Reference data not found at {REFERENCE_PATH}. Run train.py first.")

    reference_df = pd.read_csv(REFERENCE_PATH)[FEATURE_COLS]

    engine = create_engine(DATABASE_URL)
    quoted_cols = ", ".join(f'"{col}"' for col in FEATURE_COLS)
    query = f"""
        SELECT {quoted_cols}
        FROM inference_logs
        ORDER BY timestamp DESC
        LIMIT {window_size}
    """
    current_df = pd.read_sql(query, engine)

    if len(current_df) < 50:
        print(f"Not enough inference logs ({len(current_df)} rows) to evaluate drift.")
        return False

    report = Report(metrics=[DataDriftPreset(drift_share=drift_share_threshold)])
    snapshot = report.run(reference_data=reference_df, current_data=current_df)
    result_dict = snapshot.dict()

    for metric in result_dict.get("metrics", []):
        value = metric.get("value", {})
        if isinstance(value, dict) and "share" in value:
            share = float(value["share"])
            count = value.get("count", 0)
            drifted = share >= drift_share_threshold
            print(
                f"Drift check complete -> Drifted: {drifted} "
                f"({count}/{len(FEATURE_COLS)} columns drifted, share={share:.2f})"
            )
            return drifted

    print(f"Unexpected Evidently output structure: {result_dict}")
    return False

if __name__ == "__main__":
    is_drifted = check_data_drift()
    print(f"Retraining required: {is_drifted}")
