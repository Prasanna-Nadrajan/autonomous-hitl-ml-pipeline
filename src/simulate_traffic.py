import argparse
import random
import time
from typing import Any

import pandas as pd
import requests

from src.config import API_BASE_URL, CATEGORICAL_FEATURES, FEATURE_COLS, NUMERIC_FEATURES, RAW_DATA_PATH, TARGET_COLUMN


def build_payload(row: pd.Series, mode: str, rng: random.Random) -> dict[str, Any]:
    """Constructs a prediction payload for normal, covariate-drift, or concept-drift traffic."""
    payload: dict[str, Any] = {col: row[col] for col in FEATURE_COLS}
    payload["tenure"] = int(payload["tenure"])
    payload["MonthlyCharges"] = float(payload["MonthlyCharges"])
    payload["TotalCharges"] = float(payload["TotalCharges"])

    if mode == "covariate-drift":
        # Severe covariate shift: new customers on expensive month-to-month fiber
        payload["tenure"] = rng.randint(1, 3)
        payload["MonthlyCharges"] = round(rng.uniform(105.0, 140.0), 2)
        payload["TotalCharges"] = round(payload["tenure"] * payload["MonthlyCharges"], 2)
        payload["Contract"] = "Month-to-month"
        payload["InternetService"] = "Fiber optic"
        payload["PaymentMethod"] = "Electronic check"

    return payload


def simulate_traffic(
    n_requests: int = 150,
    inject_drift: bool = False,
    mode: str = "normal",
    api_base_url: str = API_BASE_URL,
    seed: int | None = None,
    batch_size: int = 1,
    auto_label_rate: float = 0.0,
    delay_seconds: float = 0.02,
) -> dict[str, int]:
    """Sends synthetic normal or drifted inference traffic and optional HITL labels to FastAPI."""
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {RAW_DATA_PATH}. Run 'make train' first.")

    resolved_mode = "covariate-drift" if inject_drift else mode
    rng = random.Random(seed)

    df = pd.read_csv(RAW_DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna(subset=NUMERIC_FEATURES + CATEGORICAL_FEATURES)

    samples = df.sample(n=n_requests, replace=True, random_state=seed)
    base_url = api_base_url.rstrip("/")

    print(
        f"Sending {n_requests} requests to {base_url} "
        f"(mode={resolved_mode}, batch_size={batch_size}, auto_label_rate={auto_label_rate})..."
    )

    success_count = 0
    labeled_count = 0
    payload_rows: list[tuple[dict[str, Any], int]] = []

    for _, row in samples.iterrows():
        payload = build_payload(row, resolved_mode, rng)
        raw_churn = str(row[TARGET_COLUMN]).strip().lower()
        base_label = 1 if raw_churn in ("yes", "1") else 0
        # Concept drift flips the underlying churn relationship without shifting features
        true_label = (1 - base_label) if resolved_mode == "concept-drift" else base_label
        payload_rows.append((payload, true_label))

    for start in range(0, len(payload_rows), max(1, batch_size)):
        chunk = payload_rows[start : start + max(1, batch_size)]
        try:
            if batch_size > 1:
                resp = requests.post(
                    f"{base_url}/predict-batch",
                    json={"records": [p for p, _ in chunk]},
                    timeout=15,
                )
                if resp.status_code != 200:
                    continue
                preds = resp.json().get("predictions", [])
            else:
                resp = requests.post(f"{base_url}/predict", json=chunk[0][0], timeout=5)
                if resp.status_code != 200:
                    continue
                preds = [resp.json()]

            success_count += len(preds)

            if auto_label_rate > 0:
                for pred_obj, (_, true_label) in zip(preds, chunk):
                    should_label = pred_obj.get("needs_review") or resolved_mode == "concept-drift"
                    if should_label and rng.random() <= auto_label_rate:
                        rev = requests.post(
                            f"{base_url}/review/{pred_obj['log_id']}",
                            json={"human_label": true_label},
                            timeout=5,
                        )
                        if rev.status_code == 200:
                            labeled_count += 1
        except requests.RequestException as exc:
            print(f"Request failed: {exc}")
            break

        if delay_seconds > 0:
            time.sleep(delay_seconds)

    print(f"Completed: {success_count}/{n_requests} predictions logged, {labeled_count} HITL labels submitted.")
    return {"sent": n_requests, "succeeded": success_count, "labeled": labeled_count}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulate production inference and drift traffic.")
    parser.add_argument("--n", type=int, default=150, help="Number of requests to send")
    parser.add_argument("--inject-drift", action="store_true", help="Alias for --mode covariate-drift")
    parser.add_argument(
        "--mode",
        choices=["normal", "covariate-drift", "concept-drift"],
        default="normal",
        help="Traffic simulation mode",
    )
    parser.add_argument("--api-url", type=str, default=API_BASE_URL, help="FastAPI base URL")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size (>1 uses /predict-batch)")
    parser.add_argument("--auto-label-rate", type=float, default=0.0, help="Probability of submitting HITL label")
    parser.add_argument("--delay", type=float, default=0.02, help="Sleep seconds between requests")
    args = parser.parse_args()

    simulate_traffic(
        n_requests=args.n,
        inject_drift=args.inject_drift,
        mode=args.mode,
        api_base_url=args.api_url,
        seed=args.seed,
        batch_size=args.batch_size,
        auto_label_rate=args.auto_label_rate,
        delay_seconds=args.delay,
    )
