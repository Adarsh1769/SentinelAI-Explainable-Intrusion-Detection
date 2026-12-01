"""Streamlit user interface for SentinelAI's existing prediction workflow."""

from __future__ import annotations

from datetime import date, datetime, time, timezone
import json
import logging
from pathlib import Path
import tempfile
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from config.config import ARTIFACTS_DIR, resolve_database_path
from src.database import (
    DatabaseError,
    count_alerts,
    delete_alert,
    get_alert,
    get_alerts,
    get_predicted_classes,
    initialize_database,
)
from src.dashboard_utils import (
    DashboardInputError,
    MAX_COMPRESSED_DOWNLOAD_BYTES,
    RESULT_PAGE_SIZE,
    append_prediction_batch,
    cleanup_result_file,
    create_compressed_export,
    create_result_file,
    empty_result_aggregates,
    read_result_page,
    save_result_file_if_confirmed,
    update_result_aggregates,
    validate_uploaded_csv,
)
from src.dashboard_theme import (
    apply_theme,
    render_metric_cards,
    render_page_header,
    render_plotly_chart,
    render_section_header,
    render_status_indicator,
)
from src.explainability import ExplanationError, ShapExplainer
from src.prediction import (
    DEFAULT_MODEL_PATH,
    PredictionError,
    expected_features,
    iter_predict_csv,
    load_model,
)

LOGGER = logging.getLogger("sentinelai.dashboard")
PAGE_NAMES = (
    "Security Overview",
    "Live Traffic Monitor",
    "Threat Intelligence",
    "Prediction Results",
    "Explainable AI Lab",
    "Alert Management",
    "Model Performance",
    "Settings & About",
)
PAGE_ICONS = {
    "Security Overview": "⌂",
    "Live Traffic Monitor": "◉",
    "Threat Intelligence": "⌖",
    "Prediction Results": "▤",
    "Explainable AI Lab": "✧",
    "Alert Management": "▣",
    "Model Performance": "⌬",
    "Settings & About": "⚙",
}
PAGE_DESCRIPTIONS = {
    "Security Overview": "A concise view of saved SentinelAI model predictions.",
    "Live Traffic Monitor": (
        "Analyze uploaded network-flow CSVs in batches. This is not live packet capture."
    ),
    "Threat Intelligence": (
        "Prediction-derived summaries from saved alert history, not an external intel feed."
    ),
    "Prediction Results": "Review bounded pages and aggregates from the current CSV run.",
    "Explainable AI Lab": "Inspect SHAP explanations for selected model predictions.",
    "Alert Management": "Filter and review saved model predictions, not confirmed incidents.",
    "Model Performance": "Review metrics recorded by the existing model evaluation run.",
    "Settings & About": "Project configuration, data sources, and operating limitations.",
}
SEVERITIES = ("LOW", "MEDIUM", "HIGH", "CRITICAL")
STATUS_OPTIONS = ("benign", "malicious")
OUTPUT_COLUMNS = {
    "sentinelai_predicted_class",
    "sentinelai_status",
    "sentinelai_confidence",
    "sentinelai_severity",
    "sentinelai_severity_score",
    "sentinelai_timestamp_utc",
    "sentinelai_error",
    "sentinelai_probabilities",
}


def _database_path() -> Path:
    return resolve_database_path()


def _show_database_diagnostic(
    error: BaseException,
    database_path: Path | None = None,
) -> None:
    details = [f"{type(error).__name__}: {error}"]
    cause = error.__cause__
    while cause is not None:
        details.append(f"{type(cause).__name__}: {cause}")
        cause = cause.__cause__
    with st.expander("Developer diagnostic"):
        st.caption(f"Configured database path: {database_path or _database_path()}")
        st.code("\nCaused by: ".join(details))


@st.cache_resource
def _cached_model() -> Any:
    return load_model()


@st.cache_resource
def _cached_explainer() -> ShapExplainer:
    return ShapExplainer(model=_cached_model(), max_rows=1, top_features=10)


@st.cache_resource
def _initialize_database_once(database_path: str) -> bool:
    initialize_database(database_path)
    return True


def _initialize_page() -> None:
    st.set_page_config(
        page_title="SentinelAI | Network Threat Analysis",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_theme()


def _show_database_error() -> None:
    database_path = _database_path()
    try:
        _initialize_database_once(str(database_path))
    except DatabaseError as exc:
        LOGGER.exception("Unable to initialize the SentinelAI alert database.")
        st.error(
            "The alert database could not be initialized. Check the configured "
            "database path and its directory/file permissions."
        )
        _show_database_diagnostic(exc)
        st.stop()


def _render_header(page: str) -> None:
    render_page_header(page, PAGE_DESCRIPTIONS.get(page, "SentinelAI security analytics."))
    st.caption(
        "Model-generated predictions are analyst triage signals, not confirmed incidents."
    )


def _read_training_results() -> dict[str, Any] | None:
    results_path = ARTIFACTS_DIR / "training_results.json"
    if not results_path.is_file():
        return None
    try:
        results = json.loads(results_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        LOGGER.exception("Unable to read the saved training evaluation results.")
        return None
    if not isinstance(results, dict):
        LOGGER.error("Saved training evaluation results have an invalid structure.")
        return None
    return results


def _render_model_performance_summary() -> None:
    results = _read_training_results()
    if results is None:
        st.info("The recorded model-evaluation artifact is unavailable.")
        return
    selected_name = results.get("selected_model")
    final_metrics = results.get("final_test_results")
    if not isinstance(final_metrics, dict):
        st.info("The saved evaluation artifact has no final holdout summary.")
        return
    metric_values = [
        final_metrics.get("accuracy"),
        final_metrics.get("f1_macro"),
        final_metrics.get("support"),
    ]
    if not all(isinstance(value, (int, float)) for value in metric_values):
        st.info("The saved evaluation artifact is missing holdout summary values.")
        return
    render_section_header("Recorded model performance")
    render_metric_cards(
        [
            ("Selected model", selected_name or "Unavailable"),
            ("Holdout accuracy", f"{final_metrics['accuracy']:.2%}"),
            ("Holdout macro F1", f"{final_metrics['f1_macro']:.4f}"),
            ("Holdout records", f"{final_metrics['support']:,}"),
        ]
    )
    st.caption(
        "Metrics are from the saved random stratified CICIDS2017 holdout; they "
        "do not establish generalization to unseen days, sessions, or networks."
    )


def _render_overview() -> None:
    _render_header("Security Overview")
    try:
        counts = count_alerts(_database_path())
        recent = get_alerts(_database_path(), limit=500)
    except DatabaseError as exc:
        LOGGER.exception("Unable to read overview data.")
        st.error("Saved prediction history could not be loaded.")
        _show_database_diagnostic(exc)
        return

    totals = counts["by_severity_and_status"]
    malicious = sum(values["malicious"] for values in totals.values())
    benign = sum(values["benign"] for values in totals.values())
    critical = sum(totals["CRITICAL"].values())
    high = sum(totals["HIGH"].values())
    medium = sum(totals["MEDIUM"].values())
    low = sum(totals["LOW"].values())

    render_metric_cards(
        [
            ("Saved predictions", f"{counts['total']:,}"),
            ("Malicious predictions", f"{malicious:,}"),
            ("Benign predictions", f"{benign:,}"),
            ("Critical severity", f"{critical:,}"),
            ("High severity", f"{high:,}"),
            ("Medium severity", f"{medium:,}"),
            ("Low severity", f"{low:,}"),
        ]
    )
    render_status_indicator("DATABASE CONNECTED")
    _render_model_performance_summary()

    if not counts["total"]:
        st.info(
            "The configured SQLite database contains no saved predictions, so "
            "there is no history to chart yet. Predictions are not saved "
            "automatically: analyze a compatible CSV, open Prediction Results, "
            "and explicitly confirm “Save Predictions to Alert History”."
        )
        return

    render_section_header("Saved prediction signals")
    st.caption(
        "Status and severity charts use all saved predictions; class and time "
        "charts summarize the 500 most recent."
    )
    left, right = st.columns(2)
    status_counts = pd.DataFrame(
        [
            {"Status": status.title(), "Predictions": count}
            for status, count in (("benign", benign), ("malicious", malicious))
        ]
    )
    render_plotly_chart(
        px.pie(status_counts, names="Status", values="Predictions", hole=0.55,
               title="All saved predictions by status"),
        container=left,
        use_container_width=True,
    )
    severity_counts = pd.DataFrame(
        [
            {"Severity": severity, "Predictions": sum(totals[severity].values())}
            for severity in ("CRITICAL", "HIGH", "MEDIUM", "LOW")
        ]
    )
    render_plotly_chart(
        px.bar(
            severity_counts,
            x="Severity",
            y="Predictions",
            color="Severity",
            category_orders={"Severity": ["CRITICAL", "HIGH", "MEDIUM", "LOW"]},
            color_discrete_map={
                "CRITICAL": "#ef4444",
                "HIGH": "#f97316",
                "MEDIUM": "#eab308",
                "LOW": "#22c55e",
            },
            title="All saved predictions by heuristic severity",
        ),
        container=right,
        use_container_width=True,
        showlegend=False,
    )
    recent_frame = pd.DataFrame(recent)
    chart_left, chart_right = st.columns(2)
    if not recent_frame.empty:
        class_counts = (
            recent_frame["predicted_class"]
            .value_counts()
            .head(10)
            .rename_axis("Predicted class")
            .reset_index(name="Predictions")
        )
        render_plotly_chart(
            px.bar(
                class_counts,
                x="Predictions",
                y="Predicted class",
                orientation="h",
                title="Most frequent predicted classes (recent 500)",
            ),
            container=chart_left,
            use_container_width=True,
        )
        timestamps = pd.to_datetime(recent_frame["timestamp"], utc=True, errors="coerce")
        history = (
            recent_frame.assign(Date=timestamps.dt.date)
            .dropna(subset=["Date"])
            .groupby(["Date", "status"], as_index=False)
            .size()
            .rename(columns={"size": "Predictions"})
        )
        if not history.empty:
            render_plotly_chart(
                px.line(
                    history,
                    x="Date",
                    y="Predictions",
                    color="status",
                    markers=True,
                    title="Prediction history over time (recent 500)",
                ),
                container=chart_right,
                use_container_width=True,
            )
        else:
            chart_right.info("Saved predictions have no parseable timestamps to chart.")
    else:
        chart_left.info("No saved prediction records are available for class counts.")
        chart_right.info("No saved prediction records are available for history.")
    render_section_header("Recent saved predictions")
    recent_alerts = pd.DataFrame(
        [
            {
                "UTC timestamp": item["timestamp"],
                "Predicted class": item["predicted_class"],
                "Status": item["status"],
                "Severity": item["severity"],
            }
            for item in recent[:5]
        ]
    )
    if recent_alerts.empty:
        st.info("There are no recent saved predictions.")
    else:
        st.dataframe(recent_alerts, use_container_width=True, hide_index=True)
    st.caption(
        "Confidence is an uncalibrated model probability. Severity is a heuristic "
        "triage aid, not a validated risk measurement."
    )


def _render_live_monitor_summary() -> None:
    result = st.session_state.get("prediction_result")
    if not isinstance(result, dict):
        st.info("Upload a compatible CSV below to begin batched traffic analysis.")
        return

    aggregates = result.get("aggregates", {})
    status_counts = aggregates.get("status_counts", {})
    severity_counts = aggregates.get("severity_counts", {})
    class_counts = aggregates.get("class_counts", {})
    render_section_header("Current upload session")
    render_status_indicator(
        "PROCESSING COMPLETE"
        if result.get("prediction_failures", 0) == 0
        else "PROCESSING WITH ERRORS"
    )
    st.caption(
        "CSV batch processing status. SentinelAI does not observe live packets "
        "or network interfaces."
    )
    render_metric_cards(
        [
            ("Traffic records", f"{result.get('processed_records', 0):,}"),
            ("Successful predictions", f"{result.get('successful_predictions', 0):,}"),
            ("Failed predictions", f"{result.get('prediction_failures', 0):,}"),
            ("Benign", f"{status_counts.get('benign', 0):,}"),
            ("Malicious", f"{status_counts.get('malicious', 0):,}"),
        ]
    )

    left, right = st.columns(2)
    if status_counts:
        status_frame = pd.DataFrame(
            [
                {"Status": str(status).title(), "Records": int(count)}
                for status, count in status_counts.items()
            ]
        )
        render_plotly_chart(
            px.pie(
                status_frame,
                names="Status",
                values="Records",
                hole=0.58,
                title="Prediction status distribution",
            ),
            container=left,
            use_container_width=True,
        )
    else:
        left.info("No prediction status counts are available for this upload.")

    if severity_counts:
        severity_frame = pd.DataFrame(
            [
                {"Severity": name, "Records": int(count)}
                for name, count in severity_counts.items()
            ]
        )
        render_plotly_chart(
            px.bar(
                severity_frame,
                x="Severity",
                y="Records",
                color="Severity",
                color_discrete_map={
                    "CRITICAL": "#fb7185",
                    "HIGH": "#f97316",
                    "MEDIUM": "#fbbf24",
                    "LOW": "#4ade80",
                },
                title="Heuristic severity distribution",
            ),
            container=right,
            use_container_width=True,
            showlegend=False,
        )
    else:
        right.info("No successful predictions are available for severity counts.")

    if class_counts:
        class_frame = (
            pd.DataFrame(
                [
                    {"Attack category": name, "Records": int(count)}
                    for name, count in class_counts.items()
                ]
            )
            .sort_values("Records", ascending=False)
            .head(12)
        )
        render_plotly_chart(
            px.bar(
                class_frame,
                x="Records",
                y="Attack category",
                orientation="h",
                title="Most frequent predicted categories",
            ),
            use_container_width=True,
        )
    else:
        st.info("No attack-category distribution is available yet.")


def _render_traffic_analysis() -> None:
    _render_header("Live Traffic Monitor")
    _render_live_monitor_summary()
    st.write(
        "Upload a CSV with the trained model's 78 CICIDS2017-compatible features. "
        "The `Label` column and other extra fields are retained in results but "
        "never passed as model features. This page processes uploaded files only; "
        "it does not monitor live network traffic."
    )
    uploaded = st.file_uploader("Choose a traffic CSV", type=["csv"], key="traffic_csv")
    batch_size = st.number_input(
        "Rows per prediction batch",
        min_value=100,
        max_value=20_000,
        value=5_000,
        step=100,
        help="Smaller batches use less working memory.",
    )
    if uploaded is None:
        st.info("Upload a CSV to inspect its columns and preview records.")
        return

    try:
        uploaded.seek(0)
        preview = pd.read_csv(uploaded, nrows=5)
        uploaded.seek(0)
        required = expected_features(_cached_model())
        schema = validate_uploaded_csv(uploaded, required)
        uploaded.seek(0)
    except FileNotFoundError:
        st.error("The trained model artifact is not available.")
        return
    except (FileNotFoundError, PredictionError, DashboardInputError,
            pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError,
            OSError, ValueError):
        LOGGER.exception("Unable to validate an uploaded traffic CSV.")
        st.error(
            "The upload could not be validated. Check that it is a readable CSV "
            "with every required model feature."
        )
        return

    st.success(
        f"CSV header is compatible. {len(schema['extra_columns'])} extra column(s) "
        "will be retained in results and ignored by the model."
    )
    st.dataframe(preview, use_container_width=True, hide_index=True)

    render_section_header("Upload and analyze traffic records")
    if st.button("Run predictions", type="primary", key="run_predictions"):
        progress = st.status("Preparing batched predictions…", expanded=True)
        result_path: Path | None = None
        processed = successful = failures = 0
        ignored_columns: list[str] = []
        aggregates = empty_result_aggregates()
        try:
            result_path = create_result_file()
            with tempfile.TemporaryDirectory(prefix="sentinelai-upload-") as temp_dir:
                csv_path = Path(temp_dir) / "uploaded_traffic.csv"
                with csv_path.open("wb") as temp_file:
                    temp_file.write(uploaded.getbuffer())
                for chunk_result in iter_predict_csv(
                    csv_path,
                    model=_cached_model(),
                    chunksize=int(batch_size),
                ):
                    append_prediction_batch(result_path, chunk_result.frame)
                    update_result_aggregates(aggregates, chunk_result.frame)
                    processed += chunk_result.processed_records
                    successful += chunk_result.successful_predictions
                    failures += chunk_result.prediction_failures
                    ignored_columns = chunk_result.ignored_columns
                    progress.update(
                        label=f"Processed {processed:,} records…",
                        state="running",
                    )
            if processed == 0:
                raise PredictionError("The uploaded CSV contains no traffic records.")
            previous = st.session_state.get("prediction_result", {})
            if not isinstance(previous, dict):
                previous = {}
            st.session_state["prediction_result"] = {
                "results_path": str(result_path),
                "archive_path": None,
                "processed_records": processed,
                "successful_predictions": successful,
                "prediction_failures": failures,
                "ignored_columns": ignored_columns,
                "aggregates": aggregates,
                "source_file": uploaded.name,
            }
            cleanup_result_file(previous.get("results_path"))
            cleanup_result_file(previous.get("archive_path"))
            st.session_state["explanation_summaries"] = {}
            st.session_state["explanation_results"] = {}
            progress.update(
                label=f"Finished: {successful:,} successful, {failures:,} failed.",
                state="complete",
            )
        except (
            DashboardInputError,
            PredictionError,
            FileNotFoundError,
            OSError,
            pd.errors.ParserError,
            pd.errors.EmptyDataError,
            UnicodeDecodeError,
        ):
            if result_path is not None:
                cleanup_result_file(result_path)
                cleanup_result_file(result_path.with_suffix(".zip"))
            LOGGER.exception("Traffic prediction failed.")
            progress.update(label="Prediction could not be completed.", state="error")
            st.error(
                "Prediction failed. Check the CSV contents and trained model, "
                "then try again. Previous successful results have been retained."
            )


def _render_threat_intelligence() -> None:
    _render_header("Threat Intelligence")
    st.info(
        "These summaries come only from saved SentinelAI model predictions. "
        "No external threat-intelligence feed, IOC lookup, or live monitoring is connected."
    )
    try:
        counts = count_alerts(_database_path())
        recent = get_alerts(_database_path(), limit=500)
    except DatabaseError as exc:
        LOGGER.exception("Unable to load prediction-derived threat summaries.")
        st.error("Saved prediction summaries could not be loaded.")
        _show_database_diagnostic(exc)
        return

    if not counts["total"]:
        st.info(
            "There are no saved predictions to summarize. Review a CSV run and "
            "explicitly save selected predictions from Prediction Results."
        )
        return

    by_severity = counts["by_severity_and_status"]
    malicious = sum(values["malicious"] for values in by_severity.values())
    critical = sum(by_severity["CRITICAL"][status] for status in STATUS_OPTIONS)
    high = sum(by_severity["HIGH"][status] for status in STATUS_OPTIONS)
    render_metric_cards(
        [
            ("Saved predictions", f"{counts['total']:,}"),
            ("Malicious predictions", f"{malicious:,}"),
            ("Critical severity", f"{critical:,}"),
            ("High severity", f"{high:,}"),
        ]
    )
    render_section_header("Prediction-derived threat profile")
    recent_frame = pd.DataFrame(recent)
    left, right = st.columns(2)
    class_counts = (
        recent_frame["predicted_class"]
        .value_counts()
        .head(12)
        .rename_axis("Predicted category")
        .reset_index(name="Saved predictions")
    )
    if not class_counts.empty:
        render_plotly_chart(
            px.bar(
                class_counts,
                x="Saved predictions",
                y="Predicted category",
                orientation="h",
                title="Most frequent saved categories (recent 500)",
            ),
            container=left,
            use_container_width=True,
        )
    else:
        left.info("No predicted categories are available to chart.")

    severity_frame = pd.DataFrame(
        [
            {
                "Severity": severity,
                "Saved predictions": sum(by_severity[severity].values()),
            }
            for severity in ("CRITICAL", "HIGH", "MEDIUM", "LOW")
        ]
    )
    render_plotly_chart(
        px.bar(
            severity_frame,
            x="Severity",
            y="Saved predictions",
            color="Severity",
            color_discrete_map={
                "CRITICAL": "#fb7185",
                "HIGH": "#f97316",
                "MEDIUM": "#fbbf24",
                "LOW": "#4ade80",
            },
            title="Saved predictions by heuristic severity",
        ),
        container=right,
        use_container_width=True,
        showlegend=False,
    )
    right.caption("Severity is a heuristic triage aid, not a validated risk measurement.")


def _display_result_frame(frame: pd.DataFrame) -> pd.DataFrame:
    display = frame.copy()
    display = display.rename(
        columns={
            "sentinelai_predicted_class": "Predicted class",
            "sentinelai_status": "Status",
            "sentinelai_confidence": "Confidence (uncalibrated)",
            "sentinelai_severity": "Heuristic severity",
            "sentinelai_error": "Prediction error",
        }
    )
    return display


def _render_prediction_results() -> None:
    _render_header("Prediction Results")
    result = st.session_state.get("prediction_result")
    if not isinstance(result, dict):
        st.info("Run predictions from Live Traffic Monitor to view results here.")
        return
    result_path = Path(result["results_path"])
    if not result_path.is_file():
        st.warning(
            "The temporary result file is no longer available. Run predictions again."
        )
        st.session_state.pop("prediction_result", None)
        return

    render_metric_cards(
        [
            ("Processed records", f"{result['processed_records']:,}"),
            ("Successful predictions", f"{result['successful_predictions']:,}"),
            ("Failed records", f"{result['prediction_failures']:,}"),
        ]
    )

    aggregates = result["aggregates"]
    class_counts = aggregates.get("class_counts", {})
    status_counts = aggregates.get("status_counts", {})
    severity_counts = aggregates.get("severity_counts", {})
    chart_left, chart_right = st.columns(2)
    if class_counts:
        class_frame = (
            pd.DataFrame(
                [{"Predicted class": key, "Records": value}
                 for key, value in class_counts.items()]
            )
            .sort_values("Records", ascending=False)
            .head(12)
        )
        render_plotly_chart(
            px.bar(
                class_frame,
                x="Records",
                y="Predicted class",
                orientation="h",
                title="Predicted class counts (all successful records)",
            ),
            container=chart_left,
            use_container_width=True,
        )
    else:
        chart_left.info("No successful predictions are available for class charts.")
    if severity_counts:
        severity_frame = pd.DataFrame(
            [{"Severity": key, "Records": value}
             for key, value in severity_counts.items()]
        )
        render_plotly_chart(
            px.bar(
                severity_frame,
                x="Severity",
                y="Records",
                color="Severity",
                color_discrete_map={
                    "CRITICAL": "#ef4444",
                    "HIGH": "#f97316",
                    "MEDIUM": "#eab308",
                    "LOW": "#22c55e",
                },
                title="Heuristic severity (all successful records)",
            ),
            container=chart_right,
            use_container_width=True,
            showlegend=False,
        )
    else:
        chart_right.info("No successful predictions are available for severity charts.")
    st.caption(
        "Status counts: "
        + ", ".join(f"{key}: {value:,}" for key, value in sorted(status_counts.items()))
    )

    classes = sorted(class_counts)
    status_filter = st.multiselect(
        "Filter displayed results by status",
        ["All", *STATUS_OPTIONS, "error"],
        default=["All"],
        key="results_status_filter",
    )
    class_filter = st.multiselect(
        "Filter displayed results by predicted class",
        ["All", *classes],
        default=["All"],
        key="results_class_filter",
    )
    severity_filter = st.multiselect(
        "Filter displayed results by heuristic severity",
        ["All", *SEVERITIES],
        default=["All"],
        key="results_severity_filter",
    )
    filters = {
        "statuses": None if "All" in status_filter else status_filter,
        "predicted_classes": None if "All" in class_filter else class_filter,
        "severities": None if "All" in severity_filter else severity_filter,
    }
    try:
        first_page, matching_count = read_result_page(
            result_path,
            0,
            statuses=filters["statuses"],
            predicted_classes=filters["predicted_classes"],
            severities=filters["severities"],
            total_rows=result["processed_records"],
        )
    except (DashboardInputError, OSError, ValueError):
        LOGGER.exception("Unable to read the requested prediction-results page.")
        st.error("The stored prediction results could not be read.")
        return
    page_count = max(1, (matching_count + RESULT_PAGE_SIZE - 1) // RESULT_PAGE_SIZE)
    page_number = st.selectbox(
        "Results page (100 records per page)",
        options=list(range(page_count)),
        format_func=lambda value: f"Page {value + 1} of {page_count}",
        key="results_page_number",
    )
    try:
        page, _ = (
            (first_page, matching_count)
            if page_number == 0
            else read_result_page(
                result_path,
                page_number,
                statuses=filters["statuses"],
                predicted_classes=filters["predicted_classes"],
                severities=filters["severities"],
                total_rows=result["processed_records"],
            )
        )
    except (DashboardInputError, OSError, ValueError):
        LOGGER.exception("Unable to load the selected prediction-results page.")
        st.error("The selected results page could not be loaded.")
        return
    if page.empty:
        st.info("No prediction records match the selected filters.")
    else:
        st.caption(
            f"Showing {len(page):,} of {matching_count:,} matching records. "
            "Only this page is loaded into the dashboard."
        )
        page_display = page.copy()
        page_display.insert(0, "Record", page_display.index + 1)
        st.dataframe(
            _display_result_frame(page_display),
            use_container_width=True,
            hide_index=True,
        )

    st.caption(
        "Predictions are not saved automatically. Model confidence is uncalibrated; "
        "severity is heuristic triage."
    )
    archive_path = result.get("archive_path")
    if archive_path and Path(archive_path).is_file():
        archive_size = Path(archive_path).stat().st_size
        if archive_size <= MAX_COMPRESSED_DOWNLOAD_BYTES:
            st.download_button(
                "Download complete results as compressed CSV (ZIP)",
                data=Path(archive_path).read_bytes(),
                file_name="sentinelai_prediction_results.zip",
                mime="application/zip",
            )
        else:
            st.warning(
                f"The compressed export is {archive_size / (1024 * 1024):.1f} MB, "
                f"above the dashboard's {MAX_COMPRESSED_DOWNLOAD_BYTES / (1024 * 1024):.0f} MB "
                "browser-download limit. Results remain available in the server-side "
                "temporary file for this session."
            )
    elif st.button("Prepare compressed CSV download", key="prepare_result_export"):
        try:
            archive, _ = create_compressed_export(result_path)
            result["archive_path"] = str(archive)
            st.rerun()
        except DashboardInputError:
            LOGGER.exception("Unable to compress prediction results.")
            st.error("The compressed prediction export could not be prepared.")

    available_predictions = int(result["successful_predictions"])
    if not available_predictions:
        st.info("There are no successful predictions to save.")
    elif result.get("saved_to_alert_history"):
        st.info(
            f"This result set has already been saved in this dashboard session "
            f"({result.get('saved_count', 0):,} predictions). Saving it again "
            "could create duplicate alerts. To choose another limit, rerun "
            "predictions. This duplicate guard does not persist across dashboard "
            "restarts."
        )
    else:
        selected_count = int(
            st.number_input(
                "Number of predictions to save",
                min_value=1,
                max_value=available_predictions,
                value=min(100, available_predictions),
                step=1,
                key=f"save_prediction_count_{result_path.name}",
            )
        )
        st.caption(
            f"Selected: {selected_count:,} of {available_predictions:,} "
            "successful predictions available. The first selected number of "
            "successful rows will be saved; failed rows are skipped and counted."
        )
        confirmed = st.checkbox(
            f"I reviewed and confirm saving the first {selected_count:,} of "
            f"{available_predictions:,} successful model predictions to Alert History.",
            key=f"confirm_save_predictions_{result_path.name}",
        )
        if st.button(
            "Save Predictions to Alert History",
            disabled=not confirmed,
            type="primary",
            key=f"save_predictions_{result_path.name}",
        ):
            try:
                saved = save_result_file_if_confirmed(
                    result_path,
                    _database_path(),
                    confirmed=confirmed,
                    max_records=selected_count,
                    source_file=result.get("source_file"),
                    ignored_columns=result.get("ignored_columns", []),
                    explanation_summaries=st.session_state.get(
                        "explanation_summaries", {}
                    ),
                )
            except DashboardInputError as exc:
                LOGGER.exception("Prediction result save validation failed.")
                st.error(str(exc))
                return
            except DatabaseError as exc:
                LOGGER.exception("Unable to save prediction results.")
                st.error("The prediction results could not be saved to alert history.")
                _show_database_diagnostic(exc)
                return
            if saved is not None:
                result["saved_to_alert_history"] = True
                result["saved_count"] = saved.saved_count
                st.session_state["prediction_result"] = result
                st.success(
                    f"Saved {saved.saved_count:,} of {selected_count:,} requested "
                    f"predictions. Skipped {saved.skipped_count:,} failed records."
                )

    if st.button("Clear temporary prediction results", key="clear_results"):
        cleanup_result_file(result_path)
        cleanup_result_file(archive_path)
        st.session_state.pop("prediction_result", None)
        st.session_state.pop("explanation_summaries", None)
        st.session_state.pop("explanation_results", None)
        st.success("Temporary prediction results cleared.")


def _render_explainability() -> None:
    _render_header("Explainable AI Lab")
    result = st.session_state.get("prediction_result")
    if not isinstance(result, dict):
        st.info("Run predictions from Live Traffic Monitor before requesting SHAP explanations.")
        return
    if not Path(result["results_path"]).is_file():
        st.warning("The temporary result file is no longer available.")
        return
    if not result["successful_predictions"]:
        st.info("No successful predictions are available to explain.")
        return
    selected = st.number_input(
        "Record number to explain",
        min_value=1,
        max_value=result["processed_records"],
        value=1,
        step=1,
        help="Select a record from the complete server-side result file.",
    )
    st.caption(
        "SHAP describes this model's behavior; it does not prove causation or "
        "confirm an incident."
    )
    row_index = int(selected) - 1
    try:
        page, _ = read_result_page(
            result["results_path"],
            row_index // RESULT_PAGE_SIZE,
            total_rows=result["processed_records"],
        )
        record = page.loc[[row_index]]
    except (DashboardInputError, KeyError, OSError, ValueError):
        LOGGER.exception("Unable to read the selected prediction for explanation.")
        st.error("The selected prediction record could not be loaded.")
        return
    if record.iloc[0]["sentinelai_status"] not in STATUS_OPTIONS:
        st.warning("This record failed prediction and cannot be explained.")
        return
    st.write(
        f"Record {int(selected):,}: "
        f"{record.iloc[0]['sentinelai_predicted_class']} "
        f"({record.iloc[0]['sentinelai_status']})"
    )
    if st.button("Generate SHAP explanation", type="primary"):
        try:
            explanation = _cached_explainer().explain_record(
                record.drop(
                    columns=[name for name in OUTPUT_COLUMNS if name in record.columns],
                    errors="ignore",
                )
            )
        except (FileNotFoundError, PredictionError, ExplanationError, ValueError):
            LOGGER.exception("Unable to generate a SHAP explanation.")
            st.error(
                "The SHAP explanation could not be generated for this record. "
                "Verify that the saved model and feature values are valid."
            )
            return
        st.session_state.setdefault("explanation_results", {})[row_index] = explanation
        st.session_state.setdefault("explanation_summaries", {})[row_index] = (
            explanation["summary"]
        )

    explanation = st.session_state.get("explanation_results", {}).get(row_index)
    if not explanation:
        return
    cols = st.columns(3)
    cols[0].metric("Predicted class", explanation["predicted_class"])
    cols[1].metric("Status", explanation["status"].title())
    confidence = explanation.get("confidence")
    cols[2].metric(
        "Predicted-class confidence",
        "Unavailable" if confidence is None else f"{confidence:.2%}",
    )
    st.caption(explanation["confidence_note"])
    contributions = pd.DataFrame(explanation["top_features"])
    contributions["Direction"] = contributions["direction"].map(
        {"toward": "Toward predicted class", "away": "Away from predicted class",
         "neutral": "Neutral"}
    )
    render_plotly_chart(
        px.bar(
            contributions.sort_values("shap_value"),
            x="shap_value",
            y="feature",
            color="Direction",
            color_discrete_map={
                "Toward predicted class": "#ef4444",
                "Away from predicted class": "#38bdf8",
                "Neutral": "#94a3b8",
            },
            orientation="h",
            title="Top SHAP contributions for the predicted class",
            labels={"shap_value": "SHAP contribution", "feature": "Feature"},
        ).add_vline(x=0, line_color="#e2e8f0"),
        use_container_width=True,
    )
    st.dataframe(
        contributions[
            ["rank", "feature", "value", "shap_value", "Direction"]
        ],
        use_container_width=True,
        hide_index=True,
    )
    st.info(explanation["summary"])
    st.caption(explanation["interpretation_note"])


def _render_alert_history() -> None:
    _render_header("Alert Management")
    st.info(
        "Entries are saved model predictions for triage, not confirmed security incidents."
    )
    try:
        counts = count_alerts(_database_path())
        classes = get_predicted_classes(_database_path())
    except DatabaseError:
        LOGGER.exception("Unable to load alert-history filters.")
        st.error("Alert history could not be loaded.")
        return

    render_section_header("Saved prediction counts")
    status_counts = st.columns(2)
    status_counts[0].metric(
        "Benign predictions",
        sum(
            values["benign"]
            for values in counts["by_severity_and_status"].values()
        ),
    )
    status_counts[1].metric(
        "Malicious predictions",
        sum(
            values["malicious"]
            for values in counts["by_severity_and_status"].values()
        ),
    )
    with st.expander("Counts by severity and status"):
        st.dataframe(
            pd.DataFrame(counts["by_severity_and_status"]).T,
            use_container_width=True,
        )

    filters = st.columns(4)
    severity = filters[0].selectbox("Severity", ["All", *SEVERITIES], key="history_severity")
    status = filters[1].selectbox("Status", ["All", *STATUS_OPTIONS], key="history_status")
    predicted_class = filters[2].selectbox(
        "Predicted class",
        ["All", *classes],
        key="history_class",
    )
    use_dates = filters[3].checkbox("Filter dates", key="history_use_dates")
    date_range = st.date_input(
        "Date range (UTC)",
        value=(date.today(), date.today()),
        disabled=not use_dates,
        key="history_dates",
    )
    start_date = end_date = None
    if use_dates and isinstance(date_range, tuple) and len(date_range) == 2:
        start_date = datetime.combine(
            date_range[0], time.min, tzinfo=timezone.utc
        )
        end_date = datetime.combine(
            date_range[1], time.max, tzinfo=timezone.utc
        )

    if st.button("Reset pagination", key="reset_history_page"):
        st.session_state["history_page"] = 0
    page_size = 50
    page = st.session_state.get("history_page", 0)
    try:
        alerts = get_alerts(
            _database_path(),
            limit=page_size,
            offset=page * page_size,
            severity=None if severity == "All" else severity,
            status=None if status == "All" else status,
            predicted_class=None if predicted_class == "All" else predicted_class,
            start_date=start_date,
            end_date=end_date,
        )
    except (DatabaseError, ValueError):
        LOGGER.exception("Unable to query alert history.")
        st.error("Alert history could not be filtered with the selected values.")
        return
    if not alerts:
        st.info("No saved predictions match the selected filters.")
        return
    alert_frame = pd.DataFrame(
        [
            {
                "ID": item["id"],
                "UTC timestamp": item["timestamp"],
                "Predicted class": item["predicted_class"],
                "Status": item["status"],
                "Confidence (uncalibrated)": item["confidence"],
                "Heuristic severity": item["severity"],
                "Source file": item["source_file"],
            }
            for item in alerts
        ]
    )
    st.dataframe(alert_frame, use_container_width=True, hide_index=True)
    previous, next_page, page_label = st.columns([1, 1, 4])
    if previous.button("Previous", disabled=page == 0):
        st.session_state["history_page"] = max(0, page - 1)
        st.rerun()
    if next_page.button("Next", disabled=len(alerts) < page_size):
        st.session_state["history_page"] = page + 1
        st.rerun()
    page_label.caption(f"Page {page + 1} · {len(alerts)} displayed")

    alert_by_id = {item["id"]: item for item in alerts}
    selected_id = st.selectbox(
        "View prediction details",
        list(alert_by_id),
        format_func=lambda alert_id: (
            f"{alert_by_id[alert_id]['predicted_class']} · {alert_id[:8]}"
        ),
    )
    try:
        selected = get_alert(selected_id, _database_path())
    except DatabaseError:
        LOGGER.exception("Unable to load selected alert details.")
        st.error("Details for the selected prediction could not be loaded.")
        return
    if selected:
        st.json(selected)
        if selected["explanation_summary"]:
            st.caption("Generated SHAP explanation summary")
            st.write(selected["explanation_summary"])
        confirm_delete = st.checkbox(
            "I confirm deleting this saved prediction.",
            key=f"confirm_delete_{selected_id}",
        )
        if st.button(
            "Delete selected prediction",
            disabled=not confirm_delete,
            key=f"delete_{selected_id}",
        ):
            try:
                deleted = delete_alert(selected_id, _database_path())
            except (DatabaseError, ValueError):
                LOGGER.exception("Unable to delete an alert-history entry.")
                st.error("The selected prediction could not be deleted.")
                return
            if deleted:
                st.success("Saved prediction deleted.")
                st.rerun()


def _render_model_performance() -> None:
    _render_header("Model Performance")
    results = _read_training_results()
    if results is None:
        st.info("The recorded training evaluation artifact is unavailable.")
        return

    validation = results.get("validation_results")
    selected_name = results.get("selected_model")
    final_metrics = results.get("final_test_results")
    if not isinstance(validation, dict) or not isinstance(final_metrics, dict):
        st.warning("The saved evaluation artifact is missing expected model metrics.")
        return
    metric_values = [
        final_metrics.get("accuracy"),
        final_metrics.get("f1_macro"),
        final_metrics.get("f1_weighted"),
        final_metrics.get("support"),
    ]
    if not all(isinstance(value, (int, float)) for value in metric_values):
        st.warning("The saved evaluation artifact is missing holdout metric values.")
        return

    render_status_indicator(f"SELECTED: {selected_name or 'UNAVAILABLE'}")
    render_section_header("Selected model — final holdout")
    render_metric_cards(
        [
            ("Accuracy", f"{final_metrics['accuracy']:.2%}"),
            ("Macro F1", f"{final_metrics['f1_macro']:.4f}"),
            ("Weighted F1", f"{final_metrics['f1_weighted']:.4f}"),
            ("Holdout records", f"{final_metrics['support']:,}"),
        ]
    )

    comparison_rows = []
    for model_name, metrics in validation.items():
        if not isinstance(metrics, dict):
            continue
        for key, label in (
            ("accuracy", "Accuracy"),
            ("f1_macro", "Macro F1"),
            ("f1_weighted", "Weighted F1"),
        ):
            value = metrics.get(key)
            if isinstance(value, (int, float)):
                comparison_rows.append(
                    {"Model": str(model_name), "Metric": label, "Score": value}
                )
    if comparison_rows:
        render_section_header("Validation model comparison")
        st.caption(
            "Logistic Regression values are recorded validation metrics only; "
            "inference uses the saved Random Forest pipeline."
        )
        render_plotly_chart(
            px.bar(
                pd.DataFrame(comparison_rows),
                x="Metric",
                y="Score",
                color="Model",
                barmode="group",
                title="Recorded validation metrics",
                range_y=[0, 1],
            ),
            use_container_width=True,
        )

    class_metrics = final_metrics.get("class_metrics")
    if isinstance(class_metrics, dict) and class_metrics:
        render_section_header("Per-class holdout metrics")
        class_frame = pd.DataFrame.from_dict(class_metrics, orient="index")
        class_frame.index.name = "Class"
        class_frame = class_frame.reset_index().rename(
            columns={
                "precision": "Precision",
                "recall": "Recall",
                "f1_score": "F1",
                "support": "Support",
                "evaluated": "Evaluated",
            }
        )
        st.dataframe(class_frame, use_container_width=True, hide_index=True)

    st.caption(
        "Evaluation uses a random stratified CICIDS2017 holdout. It does not "
        "establish generalization to unseen days, sessions, or real-world networks. "
        "Rare classes have limited test support."
    )


def _render_about() -> None:
    _render_header("Settings & About")
    render_section_header("Runtime configuration")
    model_available = DEFAULT_MODEL_PATH.is_file()
    model_label = "Random Forest artifact available" if model_available else "Model artifact unavailable"
    render_metric_cards(
        [
            ("Model pipeline", model_label),
            ("Configured database", str(_database_path())),
            ("Processing mode", "Uploaded CSV batches"),
            ("Theme", "Futuristic AI dashboard"),
        ]
    )
    st.caption(
        "The Logistic Regression classifier is represented in recorded validation "
        "metrics only; the bundled prediction pipeline is Random Forest."
    )
    render_section_header("About SentinelAI")
    st.markdown(
        """
        SentinelAI is an explainable-AI network traffic analysis prototype built
        around the saved CICIDS2017 Random Forest pipeline.

        - Prediction and feature ordering are handled by `src.prediction`.
        - Severity is assigned by transparent, configurable heuristic rules.
        - Explanations use SHAP TreeExplainer on the fitted classifier and its
          saved preprocessing representation.
        - SQLite persistence occurs only after an explicit user confirmation.

        **Limitations:** evaluation uses a random stratified CICIDS2017 holdout;
        it does not establish generalization to unseen days, sessions, or real
        networks. Related flows may cross random splits, and rare classes have
        limited test support. Confidence is uncalibrated, severity is a
        heuristic triage aid, and SHAP does not prove causation or confirm an
        incident. This app does not capture packets, block traffic, or take
        automated response actions.
        """
    )
    st.caption("Dataset source: Canadian Institute for Cybersecurity, UNB (CICIDS2017).")


def main() -> None:
    _initialize_page()
    st.sidebar.markdown(
        '<div class="sentinel-brand">◈ <span>SENTINEL</span>AI</div>',
        unsafe_allow_html=True,
    )
    st.sidebar.caption("EXPLAINABLE CYBER DEFENSE")
    selected_page = st.sidebar.radio(
        "Navigation",
        PAGE_NAMES,
        format_func=lambda page: f"{PAGE_ICONS[page]}  {page}",
    )
    with st.sidebar:
        render_status_indicator(
            "MODEL ARTIFACT AVAILABLE"
            if DEFAULT_MODEL_PATH.is_file()
            else "MODEL ARTIFACT UNAVAILABLE"
        )
        st.caption("CSV analysis only · no live packet capture")
    _show_database_error()

    renderers = {
        "Security Overview": _render_overview,
        "Live Traffic Monitor": _render_traffic_analysis,
        "Threat Intelligence": _render_threat_intelligence,
        "Prediction Results": _render_prediction_results,
        "Explainable AI Lab": _render_explainability,
        "Alert Management": _render_alert_history,
        "Model Performance": _render_model_performance,
        "Settings & About": _render_about,
    }
    renderers[selected_page]()


main()
