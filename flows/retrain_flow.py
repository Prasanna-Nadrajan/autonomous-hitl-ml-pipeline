import sys
from typing import Any

import requests
from prefect import flow, pause_flow_run, task
from prefect.artifacts import create_markdown_artifact
from prefect.input import RunInput

if "/app" not in sys.path:
    sys.path.insert(0, "/app")

from src.config import ALERT_WEBHOOK_URL, API_BASE_URL, DRIFT_SHARE_THRESHOLD, DRIFT_WINDOW_SIZE
from src.drift import evaluate_drift
from src.train import promote_model_version, train_and_evaluate


class ModelPromotionApproval(RunInput):
    approve_promotion: bool = True
    reviewer_notes: str = "Verified Challenger metrics; approved for @champion promotion."


def send_alert(message: str) -> None:
    """Sends optional Discord/Slack alert if ALERT_WEBHOOK_URL is set."""
    webhook_url = ALERT_WEBHOOK_URL.strip()
    if not webhook_url:
        return
    try:
        requests.post(webhook_url, json={"content": message, "text": message}, timeout=5)
    except Exception as exc:
        print(f"Alert webhook failed: {exc}")


def format_approval_markdown(drift_report: dict[str, Any], train_result: dict[str, Any]) -> str:
    """Formats drift diagnostics and Champion-vs-Challenger metrics as a Prefect Markdown artifact."""
    challenger_metrics = train_result.get("metrics", {})
    champion_metrics = train_result.get("champion_metrics") or {}
    version = train_result.get("version")
    champion_version = train_result.get("champion_version") or "none"

    sample_count = drift_report.get("sample_count")
    watermark_id = drift_report.get("watermark_log_id")
    drift_share = drift_report.get("drift_share", 0.0)
    drifted_count = drift_report.get("drifted_columns_count", 0)
    total_features = drift_report.get("total_features", 8)

    lines = [
        f"## Self-Healing Retraining Summary — Challenger v{version}",
        "",
        f"- **Trigger Reason:** `{drift_report.get('trigger_reason')}`",
        f"- **Samples Evaluated:** `{sample_count}` (watermark > `{watermark_id}`)",
        f"- **Drift Share:** `{drift_share:.2f}` ({drifted_count}/{total_features} features)",
        f"- **HITL Rows Included in Training:** `{train_result.get('hitl_rows_used', 0)}`",
        f"- **Quality Gate:** `{'PASSED' if train_result.get('passes_gate') else 'BLOCKED'}`",
        "",
        f"### Model Comparison (Challenger v{version} vs Champion v{champion_version})",
        "",
        "| Metric | Challenger | Champion | Delta |",
        "| :--- | :---: | :---: | :---: |",
    ]

    for metric_name in ("roc_auc", "pr_auc", "f1_score", "accuracy", "precision", "recall", "brier_score"):
        chal_val = challenger_metrics.get(metric_name)
        champ_val = champion_metrics.get(metric_name)
        if chal_val is None:
            continue
        champ_str = f"{champ_val:.4f}" if champ_val is not None else "N/A"
        delta_str = f"{chal_val - champ_val:+.4f}" if champ_val is not None else "N/A"
        lines.append(f"| `{metric_name}` | `{chal_val:.4f}` | `{champ_str}` | `{delta_str}` |")

    feature_details = drift_report.get("feature_details") or []
    if feature_details:
        lines.extend(
            [
                "",
                "### Feature Drift Breakdown",
                "",
                "| Feature | Method | Score | Threshold | Drifted |",
                "| :--- | :--- | :---: | :---: | :---: |",
            ]
        )
        for feat in feature_details:
            thr = feat.get("threshold")
            thr_str = f"{thr:.3f}" if thr is not None else "N/A"
            lines.append(
                f"| `{feat['column']}` | {feat.get('method', '')} | "
                f"`{feat.get('score', 0.0):.4f}` | `{thr_str}` | "
                f"{'YES' if feat.get('is_drifted') else 'NO'} |"
            )

    return "\n".join(lines)


@task(name="Check Data & Concept Drift", retries=1)
def detect_drift_task() -> dict[str, Any]:
    report = evaluate_drift(
        window_size=DRIFT_WINDOW_SIZE,
        drift_share_threshold=DRIFT_SHARE_THRESHOLD,
        respect_watermark=True,
        persist=True,
        save_html=True,
    )
    return report.to_dict()


@task(name="Train & Evaluate Challenger", retries=1)
def train_challenger_task(trigger_source: str = "drift_flow") -> dict[str, Any]:
    return train_and_evaluate(auto_promote=False, trigger_source=trigger_source)


@task(name="Promote Challenger to Champion")
def promote_task(
    version: str,
    challenger_roc_auc: float | None = None,
    champion_roc_auc: float | None = None,
    trigger_source: str = "drift_flow",
    reviewer_notes: str | None = None,
) -> None:
    promote_model_version(
        version=version,
        update_reference=True,
        challenger_roc_auc=challenger_roc_auc,
        champion_roc_auc=champion_roc_auc,
        trigger_source=trigger_source,
        reviewer_notes=reviewer_notes,
    )


@task(name="Reload FastAPI Model", retries=2, retry_delay_seconds=5)
def reload_api_task() -> dict[str, Any]:
    response = requests.post(f"{API_BASE_URL}/reload-model", timeout=15)
    response.raise_for_status()
    return response.json()


@flow(name="telco-churn-self-healing", log_prints=True)
def self_healing_flow(require_human_approval: bool = True) -> dict[str, Any]:
    drift_report = detect_drift_task()
    if not drift_report.get("drifted"):
        reason = drift_report.get("trigger_reason", "none")
        print(f"No significant drift detected (reason={reason}). Keeping current @champion model.")
        return {"status": "skipped", "reason": reason, "drift_report": drift_report}

    trigger_reason = drift_report.get("trigger_reason", "data_drift")
    print(f"Drift detected ({trigger_reason})! Training @challenger model with latest HITL ground truth...")
    result = train_challenger_task(trigger_source=trigger_reason)
    version = result["version"]
    challenger_auc = result["metrics"]["roc_auc"]
    champion_auc = result["champion_roc_auc"]

    try:
        create_markdown_artifact(
            markdown=format_approval_markdown(drift_report, result),
            key=f"challenger-v{version}-evaluation",
            description="Evidently drift breakdown and Champion vs Challenger evaluation",
        )
    except Exception as exc:
        print(f"Note: Could not publish Prefect Markdown artifact ({exc}).")

    if not result["passes_gate"]:
        msg = (
            f"Retraining blocked: Challenger v{version} ROC-AUC ({challenger_auc:.4f}) "
            f"did not beat Champion ({champion_auc})."
        )
        print(msg)
        send_alert(msg)
        return {"status": "blocked", "version": version, "result": result}

    reviewer_notes = "Auto-approved (require_human_approval=False)"
    if require_human_approval:
        summary = (
            f"Drift ({trigger_reason}) triggered Challenger v{version} | "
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
            return {
                "status": "rejected",
                "version": version,
                "reviewer_notes": decision.reviewer_notes,
            }

        reviewer_notes = decision.reviewer_notes
        print(f"✅ Approved by human reviewer ({reviewer_notes}). Promoting v{version}...")

    promote_task(
        version=version,
        challenger_roc_auc=challenger_auc,
        champion_roc_auc=champion_auc,
        trigger_source=trigger_reason,
        reviewer_notes=reviewer_notes,
    )
    reload_resp = reload_api_task()
    success_msg = f"🚀 Self-healing complete: v{version} is live as @champion ({reload_resp})."
    print(success_msg)
    send_alert(success_msg)
    return {"status": "promoted", "version": version, "reload": reload_resp}


if __name__ == "__main__":
    self_healing_flow.serve(
        name="drift-monitor-deployment",
        cron="*/15 * * * *",
        tags=["mlops", "self-healing", "hitl"],
    )
