import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st

_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from src.config import (  # noqa: E402
    API_BASE_URL,
    CONTRACT_TYPES,
    DRIFT_SHARE_THRESHOLD,
    DRIFT_WINDOW_SIZE,
    INTERNET_SERVICES,
    PAPERLESS_BILLING_OPTIONS,
    PAYMENT_METHODS,
    TECH_SUPPORT_OPTIONS,
)

DEFAULT_API_URL = os.getenv("API_BASE_URL", API_BASE_URL).rstrip("/")


def api_get(base_url: str, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    resp = requests.get(f"{base_url}{path}", params=params, timeout=10)
    resp.raise_for_status()
    return resp.json()


def api_post(base_url: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    resp = requests.post(f"{base_url}{path}", json=payload, timeout=30)
    resp.raise_for_status()
    return resp.json()


def _render_api_error(action: str, base_url: str, exc: requests.RequestException) -> None:
    st.error(f"{action} at `{base_url}`: {exc}")
    if "localhost" in base_url or "127.0.0.1" in base_url:
        if DEFAULT_API_URL != base_url:
            st.info(
                f"Tip: This dashboard defaults to `{DEFAULT_API_URL}` inside Docker. "
                "Click **Reset to Default URL** in the sidebar to reconnect."
            )
        else:
            st.info("Tip: Start the Inference API with `make up` or `uvicorn src.app:app --port 8001`.")


def render_overview_tab(base_url: str) -> None:
    st.subheader("Pipeline Health & Operational KPIs")
    try:
        health = api_get(base_url, "/health")
        summary = api_get(base_url, "/metrics/summary")
    except requests.RequestException as exc:
        _render_api_error("Could not reach Inference API", base_url, exc)
        return

    if not health.get("model_loaded"):
        st.warning("No `@champion` model is loaded yet. Run `make train && make reload` to register v1.")

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("API Status", health.get("status", "unknown").upper())
    col2.metric("Active @champion", f"v{summary.get('active_champion_version') or 'N/A'}")
    col3.metric("Total Predictions", summary.get("total_predictions", 0))
    col4.metric("Pending HITL Queue", summary.get("pending_review_count", 0))
    hitl_acc = summary.get("live_hitl_accuracy")
    col5.metric("Live HITL Accuracy", f"{hitl_acc:.1%}" if hitl_acc is not None else "N/A")

    st.caption(
        f"Uncertain rate: {summary.get('uncertain_rate', 0.0):.1%} | "
        f"Verified HITL labels: {summary.get('labeled_count', 0)} | "
        f"Drift watermark log ID: {summary.get('last_promoted_log_id', 0)}"
    )

    promotions = summary.get("recent_promotions", [])
    st.markdown("#### Recent Model Promotions & Rollbacks")
    if promotions:
        st.dataframe(pd.DataFrame(promotions), use_container_width=True, hide_index=True)
    else:
        st.info("No promotions recorded in operational telemetry yet.")


def render_hitl_tab(base_url: str) -> None:
    st.subheader("Human-in-the-Loop (HITL) Uncertainty Queue")
    limit = st.slider("Items per page", min_value=5, max_value=50, value=15, step=5)

    try:
        queue = api_get(base_url, "/review-queue", params={"limit": limit, "offset": 0})
    except requests.RequestException as exc:
        _render_api_error("Failed to load HITL review queue", base_url, exc)
        return

    pending = queue.get("pending_count", 0)
    items = queue.get("items", [])
    st.metric("Total Pending Reviews", pending)

    if not items:
        st.success("Review queue is empty. No uncertain predictions await labeling.")
        return

    for item in items:
        log_id = item["id"]
        prob = item["churn_probability"]
        pred_label = "Churn (1)" if item["model_prediction"] == 1 else "No Churn (0)"
        with st.container(border=True):
            info_col, btn_col = st.columns([4, 1.5])
            with info_col:
                st.markdown(
                    f"**Log #{log_id}** · Model `v{item.get('model_version') or '?'}` · "
                    f"Prediction: **{pred_label}** (`p={prob:.4f}`)"
                )
                st.caption(
                    f"Tenure: {item['tenure']}m | Monthly: ${item['MonthlyCharges']:.2f} | "
                    f"Total: ${item['TotalCharges']:.2f} | Contract: {item['Contract']} | "
                    f"Internet: {item['InternetService']} | Payment: {item['PaymentMethod']} | "
                    f"Paperless: {item['PaperlessBilling']} | TechSupport: {item['TechSupport']}"
                )
            with btn_col:
                c1, c2 = st.columns(2)
                if c1.button("No (0)", key=f"label_0_{log_id}", use_container_width=True):
                    api_post(base_url, f"/review/{log_id}", {"human_label": 0})
                    st.rerun()
                if c2.button("Churn (1)", key=f"label_1_{log_id}", type="primary", use_container_width=True):
                    api_post(base_url, f"/review/{log_id}", {"human_label": 1})
                    st.rerun()


def render_drift_tab(base_url: str) -> None:
    st.subheader("Covariate & Concept Drift Monitor")
    with st.expander("Run On-Demand Drift Check", expanded=False):
        col_a, col_b, col_c = st.columns(3)
        window_size = col_a.number_input("Window size", min_value=10, max_value=2000, value=DRIFT_WINDOW_SIZE)
        threshold = col_b.slider("Drift share threshold", 0.1, 1.0, float(DRIFT_SHARE_THRESHOLD), 0.05)
        ignore_watermark = col_c.checkbox("Ignore promotion watermark", value=True)
        if st.button("Run Drift Check Now", type="primary"):
            try:
                res = api_post(
                    base_url,
                    "/drift/check",
                    {
                        "window_size": int(window_size),
                        "drift_share_threshold": float(threshold),
                        "ignore_watermark": ignore_watermark,
                        "save_html": False,
                    },
                )
                st.success(
                    f"Completed: drifted={res['drifted']} (reason={res['trigger_reason']}, "
                    f"share={res['drift_share']:.2f}, samples={res['sample_count']})"
                )
            except requests.RequestException as exc:
                _render_api_error("Drift check failed", base_url, exc)

    try:
        drift_data = api_get(base_url, "/drift/status", params={"limit": 15})
    except requests.RequestException as exc:
        _render_api_error("Failed to fetch drift status", base_url, exc)
        return

    checks = drift_data.get("checks", [])
    if not checks:
        st.info("No drift checks recorded yet. Click 'Run Drift Check Now' above to inspect.")
        return

    latest = checks[0]
    if latest["drifted"]:
        st.warning(
            f"Latest Check Alert: **DRIFT DETECTED** (`{latest['trigger_reason']}`) — "
            f"Drift Share `{latest['drift_share']:.2f}` across `{latest['sample_count']}` samples."
        )
    else:
        st.success(
            f"Latest Check Healthy (`{latest['trigger_reason']}`) — "
            f"Drift Share `{latest['drift_share']:.2f}` across `{latest['sample_count']}` samples."
        )

    feat_details = latest.get("feature_details", [])
    if feat_details:
        feat_df = pd.DataFrame(feat_details)
        st.markdown("#### Latest Per-Feature Drift Scores")
        st.bar_chart(feat_df.set_index("column")["score"])
        st.dataframe(feat_df, use_container_width=True, hide_index=True)

    st.markdown("#### Drift Check History")
    history_df = pd.DataFrame(
        [
            {
                "id": c["id"],
                "checked_at": c["checked_at"],
                "sample_count": c["sample_count"],
                "drifted": c["drifted"],
                "trigger_reason": c["trigger_reason"],
                "drift_share": c["drift_share"],
                "hitl_accuracy": c["hitl_accuracy"],
            }
            for c in checks
        ]
    )
    st.dataframe(history_df, use_container_width=True, hide_index=True)


def render_models_tab(base_url: str) -> None:
    st.subheader("MLflow Model Registry & Zero-Downtime Controls")
    col1, col2 = st.columns([1, 2])
    if col1.button("Hot-Reload @champion"):
        try:
            res = api_post(base_url, "/reload-model")
            st.success(f"Reloaded v{res.get('model_version')} into memory.")
        except requests.RequestException as exc:
            st.error(f"Reload failed: {exc}")

    try:
        models_payload = api_get(base_url, "/models")
    except requests.RequestException as exc:
        _render_api_error("Could not query MLflow registry via API", base_url, exc)
        return

    versions = models_payload.get("versions", [])
    if not versions:
        st.info("No registered model versions found yet. Run `make train && make reload` to register v1.")
        return

    rows = []
    version_ids = []
    for item in versions:
        version_ids.append(item["version"])
        metrics = item.get("metrics", {})
        rows.append(
            {
                "version": item["version"],
                "aliases": ", ".join(item.get("aliases", [])) or "-",
                "roc_auc": metrics.get("roc_auc"),
                "pr_auc": metrics.get("pr_auc"),
                "f1_score": metrics.get("f1_score"),
                "accuracy": metrics.get("accuracy"),
                "brier_score": metrics.get("brier_score"),
                "hitl_rows_used": metrics.get("hitl_rows_used"),
                "roc_auc_delta": metrics.get("roc_auc_delta"),
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    target_ver = col2.selectbox("Rollback @champion to version", options=version_ids)
    if col2.button("Execute Rollback", type="secondary"):
        try:
            res = api_post(base_url, "/rollback-model", {"target_version": str(target_ver)})
            st.success(f"Rolled back @champion to v{res['active_champion_version']}!")
            st.rerun()
        except requests.RequestException as exc:
            st.error(f"Rollback failed: {exc}")


def render_playground_tab(base_url: str) -> None:
    st.subheader("Live Customer Churn Prediction Playground")
    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        tenure = c1.number_input("Tenure (months)", min_value=0, max_value=120, value=6)
        monthly = c2.number_input("Monthly Charges ($)", min_value=0.0, max_value=500.0, value=89.5)
        total = c3.number_input("Total Charges ($)", min_value=0.0, max_value=50000.0, value=537.0)

        c4, c5, c6 = st.columns(3)
        contract = c4.selectbox("Contract", options=CONTRACT_TYPES)
        internet = c5.selectbox("Internet Service", options=INTERNET_SERVICES, index=1)
        payment = c6.selectbox("Payment Method", options=PAYMENT_METHODS, index=2)

        c7, c8 = st.columns(2)
        paperless = c7.selectbox("Paperless Billing", options=PAPERLESS_BILLING_OPTIONS, index=1)
        tech_support = c8.selectbox("Tech Support", options=TECH_SUPPORT_OPTIONS)

        submitted = st.form_submit_button("Predict Churn", type="primary")

    if submitted:
        payload = {
            "tenure": int(tenure),
            "MonthlyCharges": float(monthly),
            "TotalCharges": float(total),
            "Contract": contract,
            "InternetService": internet,
            "PaymentMethod": payment,
            "PaperlessBilling": paperless,
            "TechSupport": tech_support,
        }
        try:
            result = api_post(base_url, "/predict", payload)
            prob = result["churn_probability"]
            st.metric("Churn Probability", f"{prob:.2%}", delta="Churn" if result["prediction"] == 1 else "Retain")
            if result["needs_review"]:
                st.warning(f"Logged as #{result['log_id']} and routed to HITL Queue (uncertain probability).")
            else:
                st.success(f"Logged as #{result['log_id']} (confident prediction, v{result['model_version']}).")
        except requests.RequestException as exc:
            _render_api_error("Prediction failed", base_url, exc)


def main() -> None:
    st.set_page_config(
        page_title="Self-Healing MLOps Control Plane",
        page_icon="🛡️",
        layout="wide",
    )
    st.title("Self-Healing MLOps Control Plane")

    with st.sidebar:
        st.header("Connection")
        if "api_base_url" not in st.session_state:
            st.session_state["api_base_url"] = DEFAULT_API_URL
        base_url = st.text_input("FastAPI Base URL", key="api_base_url").strip().rstrip("/")
        col_r1, col_r2 = st.columns(2)
        if col_r1.button("Refresh", use_container_width=True):
            st.rerun()
        if col_r2.button("Reset URL", use_container_width=True):
            st.session_state["api_base_url"] = DEFAULT_API_URL
            st.rerun()
        if DEFAULT_API_URL.startswith("http://api:"):
            st.caption(f"Docker network default: `{DEFAULT_API_URL}`")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Overview", "HITL Review Queue", "Drift Monitor", "Model Registry", "Playground"]
    )
    with tab1:
        render_overview_tab(base_url)
    with tab2:
        render_hitl_tab(base_url)
    with tab3:
        render_drift_tab(base_url)
    with tab4:
        render_models_tab(base_url)
    with tab5:
        render_playground_tab(base_url)


if __name__ == "__main__":
    main()
