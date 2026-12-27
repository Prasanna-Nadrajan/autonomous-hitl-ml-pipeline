import argparse
import random
import time

import pandas as pd
import requests

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RAW_DATA_PATH

API_URL = "http://localhost:8001/predict"


def simulate_traffic(n_requests: int = 150, inject_drift: bool = False):
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {RAW_DATA_PATH}. Run 'make train' first.")

    df = pd.read_csv(RAW_DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=NUMERIC_FEATURES + CATEGORICAL_FEATURES)

    samples = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES].sample(
        n=n_requests, replace=True, random_state=42
    )

    print(f"Sending {n_requests} requests to {API_URL} (inject_drift={inject_drift})...")

    success_count = 0
    for _, row in samples.iterrows():
        payload = row.to_dict()
        payload["tenure"] = int(payload["tenure"])
        payload["MonthlyCharges"] = float(payload["MonthlyCharges"])
        payload["TotalCharges"] = float(payload["TotalCharges"])

        if inject_drift:
            # Simulate severe covariate shift: new customers on expensive month-to-month fiber
            payload["tenure"] = random.randint(1, 3)
            payload["MonthlyCharges"] = round(random.uniform(105.0, 140.0), 2)
            payload["TotalCharges"] = round(payload["tenure"] * payload["MonthlyCharges"], 2)
            payload["Contract"] = "Month-to-month"
            payload["InternetService"] = "Fiber optic"
            payload["PaymentMethod"] = "Electronic check"

        try:
            resp = requests.post(API_URL, json=payload, timeout=5)
            if resp.status_code == 200:
                success_count += 1
        except requests.RequestException as exc:
            print(f"Request failed: {exc}")
            break

        time.sleep(0.02)

    print(f"Completed: {success_count}/{n_requests} predictions logged.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=150, help="Number of requests to send")
    parser.add_argument("--inject-drift", action="store_true", help="Inject synthetic data drift")
    args = parser.parse_args()

    simulate_traffic(n_requests=args.n, inject_drift=args.inject_drift)
