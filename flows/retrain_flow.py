import sys
import requests
from prefect import flow, task

if "/app" not in sys.path:
    sys.path.insert(0, "/app")

from src.drift import check_data_drift
from src.train import train_baseline


@task(name="Check Data Drift", retries=1)
def detect_drift_task() -> bool:
    return check_data_drift(window_size=200, drift_share_threshold=0.5)


@task(name="Retrain & Promote Champion", retries=1)
def retrain_task():
    train_baseline(promote_to_champion=True)


@task(name="Reload FastAPI Model", retries=2, retry_delay_seconds=5)
def reload_api_task():
    response = requests.post("http://api:8001/reload-model", timeout=15)
    response.raise_for_status()
    print(f"FastAPI reload response: {response.json()}")


@flow(name="telco-churn-self-healing", log_prints=True)
def self_healing_flow():
    is_drifted = detect_drift_task()
    if is_drifted:
        print("Data drift detected! Triggering automated retraining...")
        retrain_task()
        reload_api_task()
        print("Self-healing cycle complete: new @champion model is live.")
    else:
        print("No significant drift detected. Keeping current @champion model.")


if __name__ == "__main__":
    self_healing_flow.serve(
        name="drift-monitor-deployment",
        cron="*/15 * * * *",
        tags=["mlops", "self-healing"],
    )
    