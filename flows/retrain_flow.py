import os
import sys

import requests
from prefect import flow, pause_flow_run, task
from prefect.input import RunInput

if "/app" not in sys.path:
    sys.path.insert(0, "/app")

from src.drift import check_data_drift
from src.train import promote_model_version, train_and_evaluate


class ModelPromotionApproval(RunInput):
    approve_promotion: bool = True
    reviewer_notes: str = "Verified Challenger metrics; approved for @champion promotion."


def send_alert(message: str) -> None:
    """Sends optional Discord/Slack alert if ALERT_WEBHOOK_URL is set in .env."""
    webhook_url = os.getenv("ALERT_WEBHOOK_URL", "").strip()
    if not webhook_url:
        return
    try:
        requests.post(webhook_url, json={"content": message, "text": message}, timeout=5)
    except Exception as exc:
        print(f"Alert webhook failed: {exc}")


@task(name="Check Data Drift", retries=1)
def detect_drift_task() -> bool:
    return check_data_drift(window_size=200, drift_share_threshold=0.5)


@task(name="Train & Evaluate Challenger", retries=1)
def train_challenger_task() -> dict:
    # Train and register as @challenger without auto-promoting yet
    return train_and_evaluate(auto_promote=False)


@task(name="Promote Challenger to Champion")
def promote_task(version: str) -> None:
    promote_model_version(version=version, update_reference=True)


@task(name="Reload FastAPI Model", retries=2, retry_delay_seconds=5)
def reload_api_task() -> dict:
    response = requests.post("http://api:8001/reload-model", timeout=15)
    response.raise_for_status()
    return response.json()


@flow(name="telco-churn-self-healing", log_prints=True)
def self_healing_flow(require_human_approval: bool = True):
    is_drifted = detect_drift_task()
    if not is_drifted:
        print("No significant drift detected. Keeping current @champion model.")
        return

    print("Data drift detected! Training @challenger model with latest HITL ground truth...")
    result = train_challenger_task()
    version = result["version"]
    challenger_auc = result["metrics"]["roc_auc"]
    champion_auc = result["champion_roc_auc"]

    if not result["passes_gate"]:
        msg = (
            f"Retraining blocked: Challenger v{version} ROC-AUC ({challenger_auc:.4f}) "
            f"did not beat Champion ({champion_auc})."
        )
        print(msg)
        send_alert(msg)
        return

    if require_human_approval:
        summary = (
            f"Drift triggered Challenger v{version} | "
            f"Challenger ROC-AUC: {challenger_auc:.4f} vs Champion ROC-AUC: {champion_auc}. "
            "Approve promotion to @champion?"
        )
        print(f"HITL Gate: Waiting for human approval in Prefect UI -> {summary}")
        send_alert(f"⏸️ **HITL Approval Needed:** {summary}")

        decision = pause_flow_run(
            wait_for_input=ModelPromotionApproval,
            timeout=3600,
        )

        if not decision.approve_promotion:
            reject_msg = f"❌ Human reviewer rejected v{version}. Notes: {decision.reviewer_notes}"
            print(reject_msg)
            send_alert(reject_msg)
            return

        print(f"✅ Approved by human reviewer ({decision.reviewer_notes}). Promoting v{version}...")

    promote_task(version)
    reload_resp = reload_api_task()
    success_msg = f"🚀 Self-healing complete: v{version} is live as @champion ({reload_resp})."
    print(success_msg)
    send_alert(success_msg)


if __name__ == "__main__":
    self_healing_flow.serve(
        name="drift-monitor-deployment",
        cron="*/15 * * * *",
        tags=["mlops", "self-healing", "hitl"],
    )
