import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from sqlalchemy.orm import Session

from src.config import (
    CONCEPT_DRIFT_MIN_ACCURACY,
    CONCEPT_DRIFT_MIN_LABELS,
    DRIFT_MIN_SAMPLES,
    DRIFT_REPORTS_DIR,
    DRIFT_SHARE_THRESHOLD,
    DRIFT_WINDOW_SIZE,
    FEATURE_COLS,
    REFERENCE_DATA_PATH,
)
from src.db import (
    DriftCheckLog,
    InferenceLog,
    get_or_create_pipeline_state,
    init_db,
    session_scope,
)

_PVALUE_METHOD_HINTS = ("p_value", "ks", "chi", "z_test", "fisher", "anderson", "mann", "cramer")


@dataclass
class DriftReport:
    drifted: bool
    data_drifted: bool
    concept_drifted: bool
    trigger_reason: str
    drift_share: float
    drift_share_threshold: float
    drifted_columns_count: int
    total_features: int
    drifted_columns: list[str]
    feature_details: list[dict[str, Any]]
    sample_count: int
    min_log_id: int | None
    max_log_id: int | None
    hitl_sample_count: int
    hitl_accuracy: float | None
    watermark_log_id: int
    html_report_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _infer_column_drifted(method: str, value: float, threshold: float | None) -> bool:
    """Fallback classifier when Evidently test verdicts are unavailable."""
    if threshold is None:
        return False
    method_lower = (method or "").lower()
    if any(hint in method_lower for hint in _PVALUE_METHOD_HINTS):
        return value <= threshold
    return value >= threshold


def parse_evidently_snapshot(
    result_dict: dict[str, Any],
    drift_share_threshold: float,
) -> tuple[bool, float, int, list[str], list[dict[str, Any]]]:
    """Parses Evidently Report snapshot dict into overall verdict and per-feature details."""
    test_status_by_metric_id: dict[str, bool] = {}
    for test_entry in result_dict.get("tests", []):
        metric_cfg = test_entry.get("metric_config") or {}
        metric_id = metric_cfg.get("metric_id")
        if metric_id:
            status_str = str(test_entry.get("status", "")).upper()
            test_status_by_metric_id[metric_id] = status_str.endswith("FAIL")

    drift_share = 0.0
    drifted_count = 0
    feature_details: list[dict[str, Any]] = []
    drifted_columns: list[str] = []

    for metric in result_dict.get("metrics", []):
        config = metric.get("config", {})
        metric_type = str(config.get("type", ""))
        value = metric.get("value")

        if "DriftedColumnsCount" in metric_type or (isinstance(value, dict) and "share" in value):
            if isinstance(value, dict):
                drift_share = float(value.get("share", 0.0))
                drifted_count = int(round(float(value.get("count", 0))))
        elif "ValueDrift" in metric_type or "column" in config:
            column = str(config.get("column", ""))
            method = str(config.get("method", ""))
            threshold = config.get("threshold")
            threshold_f = float(threshold) if threshold is not None else None
            score_f = float(value) if isinstance(value, (int, float)) else 0.0

            metric_id = metric.get("id")
            if metric_id in test_status_by_metric_id:
                is_col_drifted = test_status_by_metric_id[metric_id]
            else:
                is_col_drifted = _infer_column_drifted(method, score_f, threshold_f)

            if is_col_drifted:
                drifted_columns.append(column)

            feature_details.append(
                {
                    "column": column,
                    "method": method,
                    "threshold": threshold_f,
                    "score": round(score_f, 4),
                    "is_drifted": is_col_drifted,
                }
            )

    if drifted_count == 0 and drifted_columns:
        drifted_count = len(drifted_columns)

    data_drifted = drift_share >= drift_share_threshold
    return data_drifted, drift_share, drifted_count, drifted_columns, feature_details


def evaluate_concept_drift(
    db: Session,
    min_log_id: int = 0,
    min_labels: int = CONCEPT_DRIFT_MIN_LABELS,
    min_accuracy: float = CONCEPT_DRIFT_MIN_ACCURACY,
) -> tuple[bool, int, float | None]:
    """Evaluates live accuracy on HITL-verified predictions produced since min_log_id."""
    rows = (
        db.query(InferenceLog.prediction, InferenceLog.human_label)
        .filter(InferenceLog.human_label.is_not(None), InferenceLog.id > min_log_id)
        .order_by(InferenceLog.id.desc())
        .all()
    )
    sample_count = len(rows)
    if sample_count == 0:
        return False, 0, None

    correct = sum(1 for pred, label in rows if int(pred) == int(label))
    accuracy = round(correct / sample_count, 4)
    concept_drifted = sample_count >= min_labels and accuracy < min_accuracy
    return concept_drifted, sample_count, accuracy


def _persist_drift_check(db: Session, report: DriftReport, window_size: int) -> None:
    """Stores drift telemetry in drift_checks and updates PipelineState.last_checked_log_id."""
    record = DriftCheckLog(
        window_size=window_size,
        sample_count=report.sample_count,
        min_log_id=report.min_log_id,
        max_log_id=report.max_log_id,
        drifted=report.drifted,
        data_drifted=report.data_drifted,
        concept_drifted=report.concept_drifted,
        drift_share=report.drift_share,
        drifted_columns_count=report.drifted_columns_count,
        total_features=report.total_features,
        drifted_columns_json=json.dumps(report.drifted_columns),
        feature_scores_json=json.dumps(report.feature_details),
        hitl_sample_count=report.hitl_sample_count,
        hitl_accuracy=report.hitl_accuracy,
        trigger_reason=report.trigger_reason,
    )
    db.add(record)
    if report.max_log_id is not None:
        state = get_or_create_pipeline_state(db)
        state.last_checked_log_id = max(state.last_checked_log_id, report.max_log_id)
    db.flush()


def evaluate_drift(
    window_size: int = DRIFT_WINDOW_SIZE,
    min_samples: int = DRIFT_MIN_SAMPLES,
    drift_share_threshold: float = DRIFT_SHARE_THRESHOLD,
    respect_watermark: bool = True,
    persist: bool = True,
    save_html: bool = False,
    db: Session | None = None,
    reference_path: Path = REFERENCE_DATA_PATH,
) -> DriftReport:
    """
    Evaluates covariate data drift (Evidently AI) and HITL concept drift against reference data.
    When respect_watermark=True, only evaluates inference logs arriving after the last model promotion.
    """
    if not reference_path.exists():
        raise FileNotFoundError(f"Reference data not found at {reference_path}. Run train.py first.")

    reference_df = pd.read_csv(reference_path)[FEATURE_COLS]

    def _run_with_session(session: Session) -> DriftReport:
        state = get_or_create_pipeline_state(session)
        watermark_id = state.last_promoted_log_id if respect_watermark else 0

        query = session.query(InferenceLog).filter(InferenceLog.id > watermark_id)
        rows = query.order_by(InferenceLog.id.desc()).limit(window_size).all()

        concept_drifted, hitl_count, hitl_accuracy = evaluate_concept_drift(
            session, min_log_id=watermark_id
        )

        if not rows:
            report = DriftReport(
                drifted=concept_drifted,
                data_drifted=False,
                concept_drifted=concept_drifted,
                trigger_reason="concept_drift" if concept_drifted else "insufficient_samples",
                drift_share=0.0,
                drift_share_threshold=drift_share_threshold,
                drifted_columns_count=0,
                total_features=len(FEATURE_COLS),
                drifted_columns=[],
                feature_details=[],
                sample_count=0,
                min_log_id=None,
                max_log_id=None,
                hitl_sample_count=hitl_count,
                hitl_accuracy=hitl_accuracy,
                watermark_log_id=watermark_id,
            )
            if persist:
                _persist_drift_check(session, report, window_size)
            return report

        min_log_id = min(r.id for r in rows)
        max_log_id = max(r.id for r in rows)
        sample_count = len(rows)

        if sample_count < min_samples:
            print(
                f"Not enough new inference logs ({sample_count}/{min_samples} rows "
                f"since log id > {watermark_id}) to evaluate covariate drift."
            )
            report = DriftReport(
                drifted=concept_drifted,
                data_drifted=False,
                concept_drifted=concept_drifted,
                trigger_reason="concept_drift" if concept_drifted else "insufficient_samples",
                drift_share=0.0,
                drift_share_threshold=drift_share_threshold,
                drifted_columns_count=0,
                total_features=len(FEATURE_COLS),
                drifted_columns=[],
                feature_details=[],
                sample_count=sample_count,
                min_log_id=min_log_id,
                max_log_id=max_log_id,
                hitl_sample_count=hitl_count,
                hitl_accuracy=hitl_accuracy,
                watermark_log_id=watermark_id,
            )
            if persist:
                _persist_drift_check(session, report, window_size)
            return report

        current_records = [{col: getattr(r, col) for col in FEATURE_COLS} for r in rows]
        current_df = pd.DataFrame(current_records)[FEATURE_COLS]

        evidently_report = Report(
            metrics=[DataDriftPreset(drift_share=drift_share_threshold)],
            include_tests=True,
        )
        snapshot = evidently_report.run(reference_data=reference_df, current_data=current_df)
        result_dict = snapshot.dict()

        data_drifted, share, count, drifted_cols, feature_details = parse_evidently_snapshot(
            result_dict, drift_share_threshold
        )

        html_report_path: str | None = None
        if save_html:
            DRIFT_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
            ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            out_path = DRIFT_REPORTS_DIR / f"drift_report_{ts}.html"
            snapshot.save_html(str(out_path))
            html_report_path = str(out_path)

        drifted = data_drifted or concept_drifted
        if data_drifted and concept_drifted:
            reason = "data_and_concept_drift"
        elif data_drifted:
            reason = "data_drift"
        elif concept_drifted:
            reason = "concept_drift"
        else:
            reason = "none"

        report = DriftReport(
            drifted=drifted,
            data_drifted=data_drifted,
            concept_drifted=concept_drifted,
            trigger_reason=reason,
            drift_share=round(share, 4),
            drift_share_threshold=drift_share_threshold,
            drifted_columns_count=count,
            total_features=len(FEATURE_COLS),
            drifted_columns=drifted_cols,
            feature_details=feature_details,
            sample_count=sample_count,
            min_log_id=min_log_id,
            max_log_id=max_log_id,
            hitl_sample_count=hitl_count,
            hitl_accuracy=hitl_accuracy,
            watermark_log_id=watermark_id,
            html_report_path=html_report_path,
        )

        print(
            f"Drift check complete -> Drifted: {report.drifted} (reason={report.trigger_reason}, "
            f"{count}/{len(FEATURE_COLS)} columns drifted, share={share:.2f}, "
            f"samples={sample_count}, watermark>{watermark_id})"
        )

        if persist:
            _persist_drift_check(session, report, window_size)
        return report

    if db is not None:
        return _run_with_session(db)

    init_db()
    with session_scope() as session:
        return _run_with_session(session)


def check_data_drift(
    window_size: int = DRIFT_WINDOW_SIZE,
    drift_share_threshold: float = DRIFT_SHARE_THRESHOLD,
    respect_watermark: bool = True,
) -> bool:
    """Backward-compatible boolean wrapper around evaluate_drift()."""
    report = evaluate_drift(
        window_size=window_size,
        drift_share_threshold=drift_share_threshold,
        respect_watermark=respect_watermark,
    )
    return report.drifted


if __name__ == "__main__":
    report = evaluate_drift(respect_watermark=False, persist=False, save_html=True)
    print(f"Retraining required: {report.drifted} (reason={report.trigger_reason})")
