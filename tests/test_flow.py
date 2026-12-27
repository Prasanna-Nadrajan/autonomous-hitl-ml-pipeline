from types import SimpleNamespace
from unittest.mock import patch

import flows.retrain_flow as flow_module


def test_format_approval_markdown_renders_tables():
    drift_report = {
        "trigger_reason": "data_drift",
        "sample_count": 100,
        "watermark_log_id": 50,
        "drift_share": 0.75,
        "drifted_columns_count": 6,
        "total_features": 8,
        "feature_details": [
            {
                "column": "MonthlyCharges",
                "method": "Wasserstein distance (normed)",
                "score": 1.89,
                "threshold": 0.1,
                "is_drifted": True,
            }
        ],
    }
    train_result = {
        "version": "4",
        "champion_version": "3",
        "hitl_rows_used": 15,
        "passes_gate": True,
        "metrics": {"roc_auc": 0.852, "f1_score": 0.61},
        "champion_metrics": {"roc_auc": 0.831, "f1_score": 0.58},
    }
    md = flow_module.format_approval_markdown(drift_report, train_result)
    assert "Challenger v4" in md
    assert "Champion v3" in md
    assert "MonthlyCharges" in md
    assert "+0.0210" in md


def test_task_wrappers_delegate_to_core_modules():
    fake_report = SimpleNamespace(to_dict=lambda: {"drifted": False, "trigger_reason": "none"})
    with patch("flows.retrain_flow.evaluate_drift", return_value=fake_report):
        assert flow_module.detect_drift_task.fn() == {"drifted": False, "trigger_reason": "none"}

    with patch("flows.retrain_flow.train_and_evaluate", return_value={"version": "2"}) as mock_train:
        assert flow_module.train_challenger_task.fn("data_drift") == {"version": "2"}
        mock_train.assert_called_once_with(auto_promote=False, trigger_source="data_drift")

    with patch("flows.retrain_flow.promote_model_version") as mock_promote:
        flow_module.promote_task.fn("2", 0.85, 0.82, "data_drift", "LGTM")
        mock_promote.assert_called_once()


def test_self_healing_flow_skips_when_no_drift():
    with (
        patch.object(
            flow_module,
            "detect_drift_task",
            return_value={"drifted": False, "trigger_reason": "insufficient_samples"},
        ),
        patch.object(flow_module, "train_challenger_task") as mock_train,
    ):
        result = flow_module.self_healing_flow.fn(require_human_approval=False)

    assert result["status"] == "skipped"
    assert result["reason"] == "insufficient_samples"
    mock_train.assert_not_called()


def test_self_healing_flow_blocks_on_failed_quality_gate():
    drift_payload = {"drifted": True, "trigger_reason": "data_drift", "sample_count": 100}
    train_payload = {
        "version": "5",
        "champion_version": "3",
        "champion_roc_auc": 0.85,
        "metrics": {"roc_auc": 0.76},
        "passes_gate": False,
    }
    with (
        patch.object(flow_module, "detect_drift_task", return_value=drift_payload),
        patch.object(flow_module, "train_challenger_task", return_value=train_payload),
        patch.object(flow_module, "create_markdown_artifact"),
        patch.object(flow_module, "send_alert") as mock_alert,
        patch.object(flow_module, "promote_task") as mock_promote,
    ):
        result = flow_module.self_healing_flow.fn(require_human_approval=True)

    assert result["status"] == "blocked"
    mock_alert.assert_called_once()
    mock_promote.assert_not_called()


def test_self_healing_flow_stops_when_human_rejects():
    drift_payload = {"drifted": True, "trigger_reason": "data_drift", "sample_count": 100}
    train_payload = {
        "version": "5",
        "champion_version": "3",
        "champion_roc_auc": 0.82,
        "metrics": {"roc_auc": 0.86},
        "passes_gate": True,
    }
    with (
        patch.object(flow_module, "detect_drift_task", return_value=drift_payload),
        patch.object(flow_module, "train_challenger_task", return_value=train_payload),
        patch.object(flow_module, "create_markdown_artifact"),
        patch.object(
            flow_module,
            "pause_flow_run",
            return_value=SimpleNamespace(approve_promotion=False, reviewer_notes="Need more labels"),
        ),
        patch.object(flow_module, "send_alert"),
        patch.object(flow_module, "promote_task") as mock_promote,
        patch.object(flow_module, "reload_api_task") as mock_reload,
    ):
        result = flow_module.self_healing_flow.fn(require_human_approval=True)

    assert result["status"] == "rejected"
    mock_promote.assert_not_called()
    mock_reload.assert_not_called()


def test_self_healing_flow_promotes_and_reloads_on_approval():
    drift_payload = {"drifted": True, "trigger_reason": "concept_drift", "sample_count": 80}
    train_payload = {
        "version": "6",
        "champion_version": "3",
        "champion_roc_auc": 0.82,
        "metrics": {"roc_auc": 0.87},
        "passes_gate": True,
    }
    with (
        patch.object(flow_module, "detect_drift_task", return_value=drift_payload),
        patch.object(flow_module, "train_challenger_task", return_value=train_payload),
        patch.object(flow_module, "create_markdown_artifact"),
        patch.object(
            flow_module,
            "pause_flow_run",
            return_value=SimpleNamespace(approve_promotion=True, reviewer_notes="Looks great"),
        ),
        patch.object(flow_module, "send_alert"),
        patch.object(flow_module, "promote_task") as mock_promote,
        patch.object(
            flow_module,
            "reload_api_task",
            return_value={"status": "reloaded", "model_version": "6"},
        ) as mock_reload,
    ):
        result = flow_module.self_healing_flow.fn(require_human_approval=True)

    assert result["status"] == "promoted"
    assert result["version"] == "6"
    mock_promote.assert_called_once()
    mock_reload.assert_called_once()
