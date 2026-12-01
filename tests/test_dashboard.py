from io import StringIO
from pathlib import Path

import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from streamlit.testing.v1 import AppTest

from src.dashboard_utils import (
    DashboardInputError,
    append_prediction_batch,
    cleanup_result_file,
    create_compressed_export,
    create_result_file,
    empty_result_aggregates,
    export_results_csv,
    read_result_page,
    save_result_file_if_confirmed,
    save_results_if_confirmed,
    update_result_aggregates,
    validate_uploaded_csv,
)
from src.database import (
    DatabaseError,
    count_alerts,
    get_alert,
    get_alerts,
    save_prediction,
)
from src.explainability import ShapExplainer
from src.prediction import BatchPredictionResult, OUTPUT_COLUMNS
from src.prediction import iter_predict_csv


def _batch_result() -> BatchPredictionResult:
    frame = pd.DataFrame(
        {
            OUTPUT_COLUMNS["timestamp"]: ["2026-12-01T04:00:00+00:00"],
            OUTPUT_COLUMNS["predicted_class"]: ["DDoS"],
            OUTPUT_COLUMNS["status"]: ["malicious"],
            OUTPUT_COLUMNS["confidence"]: [0.91],
            OUTPUT_COLUMNS["severity"]: ["CRITICAL"],
            OUTPUT_COLUMNS["severity_score"]: [79],
            OUTPUT_COLUMNS["error"]: [None],
            "Flow Duration": [12.5],
        }
    )
    return BatchPredictionResult(
        frame=frame,
        processed_records=1,
        successful_predictions=1,
        prediction_failures=0,
        ignored_columns=[],
    )


def _result_frame(successful_count: int, failed_positions=()) -> pd.DataFrame:
    failed_positions = set(failed_positions)
    rows = []
    successful_index = 0
    for row_index in range(successful_count + len(failed_positions)):
        if row_index in failed_positions:
            rows.append(
                {
                    "sentinelai_timestamp_utc": "2026-12-01T04:00:00+00:00",
                    "sentinelai_predicted_class": None,
                    "sentinelai_status": "error",
                    "sentinelai_confidence": None,
                    "sentinelai_severity": None,
                    "sentinelai_error": "invalid test row",
                    "Flow ID": -1,
                }
            )
            continue
        timestamp = (
            pd.Timestamp("2026-12-01T04:00:00+00:00")
            + pd.Timedelta(seconds=successful_index)
        )
        rows.append(
            {
                "sentinelai_timestamp_utc": timestamp.isoformat(),
                "sentinelai_predicted_class": "DDoS",
                "sentinelai_status": "malicious",
                "sentinelai_confidence": 0.9,
                "sentinelai_severity": "HIGH",
                "sentinelai_error": None,
                "Flow ID": successful_index,
            }
        )
        successful_index += 1
    return pd.DataFrame(rows)


def test_csv_header_validation_accepts_label_and_extra_fields():
    csv = StringIO(" Label , feature_a , feature_b ,note\nBENIGN,1,2,x\n")

    schema = validate_uploaded_csv(csv, ["feature_a", "feature_b"])

    assert schema["columns"] == ["Label", "feature_a", "feature_b", "note"]
    assert schema["missing_features"] == []
    assert schema["extra_columns"] == ["Label", "note"]


def test_csv_header_validation_rejects_missing_or_duplicate_features():
    with pytest.raises(DashboardInputError, match="missing 1 required"):
        validate_uploaded_csv(StringIO("feature_a\n1\n"), ["feature_a", "feature_b"])
    with pytest.raises(DashboardInputError, match="duplicate column"):
        validate_uploaded_csv(StringIO("feature_a, feature_a\n1,2\n"), ["feature_a"])


def test_csv_export_preserves_result_columns_and_utf8():
    frame = pd.DataFrame({"Predicted class": ["Web Attack � XSS"], "Status": ["malicious"]})

    output = export_results_csv(frame)

    assert output.startswith(b"\xef\xbb\xbf")
    assert "Predicted class" in output.decode("utf-8-sig")
    assert "Web Attack � XSS" in output.decode("utf-8-sig")


def test_actual_predictions_stream_in_batches_to_disk_with_pages_aggregates_and_zip(
    tmp_path,
    fitted_small_model,
):
    source = tmp_path / "large-input.csv"
    records = pd.DataFrame(
        {
            "flow_bytes": [10, 90] * 502,
            "flow_packets": [1, 9] * 502,
            "Label": ["BENIGN", "DDoS"] * 502,
            "original_note": [f"source-{number}" for number in range(1004)],
        }
    )
    records.to_csv(source, index=False)
    result_path = create_result_file()
    processed = successful = failures = 0
    aggregates = empty_result_aggregates()
    batch_sizes = []
    try:
        for batch in iter_predict_csv(
            source,
            model=fitted_small_model,
            chunksize=73,
        ):
            batch_sizes.append(batch.processed_records)
            append_prediction_batch(result_path, batch.frame)
            update_result_aggregates(aggregates, batch.frame)
            processed += batch.processed_records
            successful += batch.successful_predictions
            failures += batch.prediction_failures

        assert len(batch_sizes) > 1
        assert max(batch_sizes) <= 73
        assert (processed, successful, failures) == (1004, 1004, 0)
        assert sum(aggregates["class_counts"].values()) == successful
        assert sum(aggregates["severity_counts"].values()) == successful

        page, total = read_result_page(result_path, 10, page_size=100, total_rows=processed)
        assert len(page) == 4
        assert total == 1004
        assert page.index.tolist() == [1000, 1001, 1002, 1003]
        assert page["original_note"].tolist() == [
            "source-1000", "source-1001", "source-1002", "source-1003"
        ]
        malicious_page, malicious_total = read_result_page(
            result_path,
            0,
            page_size=100,
            statuses=["malicious"],
        )
        assert len(malicious_page) == 100
        assert malicious_total == 502

        archive, compressed_size = create_compressed_export(result_path)
        assert archive.exists()
        assert compressed_size == archive.stat().st_size
        import zipfile

        with zipfile.ZipFile(archive) as compressed:
            with compressed.open(result_path.name) as csv_stream:
                exported = pd.read_csv(csv_stream)
        assert len(exported) == 1004
        assert exported["original_note"].iloc[[0, -1]].tolist() == [
            "source-0", "source-1003"
        ]
        cleanup_result_file(archive)
    finally:
        cleanup_result_file(result_path)


@pytest.fixture
def fitted_small_model():
    features = pd.DataFrame(
        {
            "flow_bytes": [10, 12, 14, 90, 92, 94],
            "flow_packets": [1, 2, 1, 9, 8, 10],
        }
    )
    labels = ["BENIGN", "BENIGN", "BENIGN", "DDoS", "DDoS", "DDoS"]
    preprocessor = ColumnTransformer(
        [
            (
                "numeric",
                SimpleImputer(strategy="median"),
                ["flow_bytes", "flow_packets"],
            )
        ]
    )
    model = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(n_estimators=10, random_state=42),
            ),
        ]
    )
    model.fit(features, labels)
    return model


def test_database_save_requires_explicit_confirmation_and_stores_generated_summary(tmp_path):
    database_path = tmp_path / "dashboard.db"
    batch = _batch_result()

    assert save_results_if_confirmed(
        batch,
        database_path,
        confirmed=False,
        source_file="traffic.csv",
    ) is None
    assert not database_path.exists()

    saved = save_results_if_confirmed(
        batch,
        database_path,
        confirmed=True,
        source_file="traffic.csv",
        explanation_summaries={0: "Flow Duration pushed the model toward DDoS."},
    )

    assert saved is not None
    assert saved.saved_count == 1
    stored = get_alert(saved.alert_ids[0], database_path)
    assert stored["source_file"] == "traffic.csv"
    assert stored["explanation_summary"] == "Flow Duration pushed the model toward DDoS."
    assert count_alerts(database_path)["total"] == 1


def test_streamed_result_save_is_confirmation_gated_and_skips_failures(
    tmp_path,
):
    result_path = create_result_file()
    database_path = tmp_path / "streamed-results.db"
    frame = pd.DataFrame(
        {
            "sentinelai_timestamp_utc": [
                "2026-12-01T04:00:00+00:00",
                "2026-12-01T04:01:00+00:00",
            ],
            "sentinelai_predicted_class": ["DDoS", None],
            "sentinelai_status": ["malicious", "error"],
            "sentinelai_confidence": [0.9, None],
            "sentinelai_severity": ["CRITICAL", None],
            "sentinelai_error": [None, "invalid row"],
            "Flow Duration": [12.5, 15.0],
        }
    )
    try:
        append_prediction_batch(result_path, frame)
        assert save_result_file_if_confirmed(
            result_path,
            database_path,
            confirmed=False,
        ) is None
        assert not database_path.exists()

        saved = save_result_file_if_confirmed(
            result_path,
            database_path,
            confirmed=True,
            source_file="flows.csv",
            explanation_summaries={0: "Flow Duration contributed toward DDoS."},
        )

        assert saved is not None
        assert saved.saved_count == 1
        assert saved.skipped_count == 1
        assert saved.alert_ids == []
        assert count_alerts(database_path)["total"] == 1
        alert = get_alerts(database_path)[0]
        assert alert["record_metadata"] == {"Flow Duration": 12.5}
        assert alert["explanation_summary"] == "Flow Duration contributed toward DDoS."
    finally:
        cleanup_result_file(result_path)
        cleanup_result_file(result_path.with_suffix(".zip"))


@pytest.mark.parametrize("limit", [1, 100, 105])
def test_streamed_result_save_limits_first_successful_rows(
    tmp_path,
    limit,
):
    result_path = create_result_file()
    database_path = tmp_path / f"save-limit-{limit}.db"
    frame = _result_frame(105, failed_positions={30, 80})
    try:
        append_prediction_batch(result_path, frame)
        saved = save_result_file_if_confirmed(
            result_path,
            database_path,
            confirmed=True,
            max_records=limit,
            chunksize=17,
        )

        assert saved is not None
        assert saved.saved_count == limit
        assert saved.skipped_count == 2
        records = get_alerts(database_path, limit=500)
        assert len(records) == limit
        assert {
            record["record_metadata"]["Flow ID"] for record in records
        } == set(range(limit))
        assert count_alerts(database_path)["total"] == limit
    finally:
        cleanup_result_file(result_path)
        cleanup_result_file(result_path.with_suffix(".zip"))


@pytest.mark.parametrize("invalid_limit", [0, -1, 1.5, True])
def test_streamed_result_save_rejects_invalid_limit(tmp_path, invalid_limit):
    result_path = create_result_file()
    database_path = tmp_path / "invalid-save-limit.db"
    try:
        append_prediction_batch(result_path, _result_frame(3))

        with pytest.raises(DashboardInputError, match="positive whole number"):
            save_result_file_if_confirmed(
                result_path,
                database_path,
                confirmed=True,
                max_records=invalid_limit,
            )

        assert not database_path.exists()
    finally:
        cleanup_result_file(result_path)
        cleanup_result_file(result_path.with_suffix(".zip"))


def test_streamed_result_save_rejects_limit_above_available_and_rolls_back(
    tmp_path,
):
    result_path = create_result_file()
    database_path = tmp_path / "limit-above-available.db"
    try:
        append_prediction_batch(result_path, _result_frame(3))

        with pytest.raises(DashboardInputError, match="contains only 3"):
            save_result_file_if_confirmed(
                result_path,
                database_path,
                confirmed=True,
                max_records=4,
                chunksize=1,
            )

        assert count_alerts(database_path)["total"] == 0
    finally:
        cleanup_result_file(result_path)
        cleanup_result_file(result_path.with_suffix(".zip"))


def test_streamed_result_save_rolls_back_if_later_row_is_invalid(tmp_path):
    result_path = create_result_file()
    database_path = tmp_path / "invalid-row-rollback.db"
    invalid_row = _result_frame(1).iloc[0].to_dict()
    invalid_row["sentinelai_status"] = "unexpected"
    try:
        append_prediction_batch(
            result_path,
            pd.concat(
                [_result_frame(1), pd.DataFrame([invalid_row])],
                ignore_index=True,
            ),
        )

        with pytest.raises(DatabaseError, match="nothing was saved"):
            save_result_file_if_confirmed(
                result_path,
                database_path,
                confirmed=True,
                max_records=1,
                chunksize=1,
            )

        assert count_alerts(database_path)["total"] == 0
    finally:
        cleanup_result_file(result_path)
        cleanup_result_file(result_path.with_suffix(".zip"))


def test_alert_history_filters_use_isolated_database(tmp_path):
    database_path = tmp_path / "history-filters.db"
    save_prediction(
        {
            "timestamp": "2026-12-01T04:00:00+00:00",
            "predicted_class": "DDoS",
            "status": "malicious",
            "confidence": 0.9,
            "severity": "CRITICAL",
        },
        database_path=database_path,
    )

    filtered = get_alerts(
        database_path,
        severity="CRITICAL",
        status="malicious",
        predicted_class="DDoS",
        start_date="2026-12-01T00:00:00+00:00",
        end_date="2026-12-01T23:59:59+00:00",
    )

    assert len(filtered) == 1
    assert filtered[0]["predicted_class"] == "DDoS"


def test_dashboard_starts_with_empty_temporary_database(monkeypatch, tmp_path):
    database_path = tmp_path / "streamlit-test.db"
    monkeypatch.setenv("SENTINELAI_DB_PATH", str(database_path))
    app_path = Path(__file__).resolve().parents[1] / "app.py"

    app = AppTest.from_file(str(app_path)).run(timeout=30)

    assert not app.exception
    assert any("configured SQLite database contains no saved predictions" in item.value for item in app.info)
    assert count_alerts(database_path)["total"] == 0


def test_database_initialization_error_shows_path_and_underlying_cause(
    monkeypatch,
    tmp_path,
):
    parent_file = tmp_path / "not-a-directory"
    parent_file.write_text("existing", encoding="utf-8")
    monkeypatch.setenv(
        "SENTINELAI_DB_PATH",
        str(parent_file / "alerts.db"),
    )
    app_path = Path(__file__).resolve().parents[1] / "app.py"

    app = AppTest.from_file(str(app_path)).run(timeout=30)

    assert any("alert database could not be initialized" in item.value for item in app.error)
    diagnostic = "\n".join(
        item.value
        for collection in (app.code, app.caption, app.markdown, app.error)
        for item in collection
    )
    assert str(parent_file / "alerts.db") in diagnostic
    assert "FileExistsError" in diagnostic


def test_overview_with_saved_alerts_renders_database_metrics_and_charts(
    monkeypatch,
    tmp_path,
):
    database_path = tmp_path / "overview-with-alerts.db"
    monkeypatch.setenv("SENTINELAI_DB_PATH", str(database_path))
    save_prediction(
        {
            "timestamp": "2026-12-01T04:00:00+00:00",
            "predicted_class": "DDoS",
            "status": "malicious",
            "confidence": 0.9,
            "severity": "CRITICAL",
        },
        database_path=database_path,
    )
    save_prediction(
        {
            "timestamp": "2026-12-01T04:05:00+00:00",
            "predicted_class": "BENIGN",
            "status": "benign",
            "confidence": 0.95,
            "severity": "LOW",
        },
        database_path=database_path,
    )
    app_path = Path(__file__).resolve().parents[1] / "app.py"

    app = AppTest.from_file(str(app_path)).run(timeout=30)

    assert not app.exception
    rendered = "\n".join(item.value for item in app.markdown)
    assert "Saved predictions" in rendered
    assert 'class="sentinel-metric-value">2<' in rendered
    assert 'class="sentinel-metric-value">1<' in rendered
    assert len(app.get("plotly_chart")) >= 4


def test_disk_backed_results_survive_streamlit_reruns(monkeypatch, tmp_path):
    database_path = tmp_path / "rerun.db"
    monkeypatch.setenv("SENTINELAI_DB_PATH", str(database_path))
    result_path = create_result_file()
    frame = _batch_result().frame
    aggregates = empty_result_aggregates()
    update_result_aggregates(aggregates, frame)
    append_prediction_batch(result_path, frame)
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=30)
    app.session_state["prediction_result"] = {
        "results_path": str(result_path),
        "archive_path": None,
        "processed_records": 1,
        "successful_predictions": 1,
        "prediction_failures": 0,
        "ignored_columns": [],
        "aggregates": aggregates,
        "source_file": "actual-upload.csv",
    }

    try:
        app.radio[0].set_value("Prediction Results")
        app.run(timeout=30)
        assert not app.exception
        assert Path(app.session_state["prediction_result"]["results_path"]).is_file()
        app.run(timeout=30)
        assert not app.exception
        assert app.session_state["prediction_result"]["processed_records"] == 1
    finally:
        cleanup_result_file(result_path)


def test_prediction_results_shows_default_save_limit_and_session_duplicate_guard(
    monkeypatch,
    tmp_path,
):
    database_path = tmp_path / "save-limit-ui.db"
    monkeypatch.setenv("SENTINELAI_DB_PATH", str(database_path))
    result_path = create_result_file()
    frame = _result_frame(150)
    aggregates = empty_result_aggregates()
    update_result_aggregates(aggregates, frame)
    append_prediction_batch(result_path, frame)
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=30)
    app.session_state["prediction_result"] = {
        "results_path": str(result_path),
        "archive_path": None,
        "processed_records": 150,
        "successful_predictions": 150,
        "prediction_failures": 0,
        "ignored_columns": [],
        "aggregates": aggregates,
        "source_file": "actual-upload.csv",
    }

    try:
        app.radio[0].set_value("Prediction Results")
        app.run(timeout=30)
        assert not app.exception
        assert app.number_input[0].label == "Number of predictions to save"
        assert app.number_input[0].value == 100
        assert any("Selected: 100 of 150" in item.value for item in app.caption)

        app.session_state["prediction_result"]["saved_to_alert_history"] = True
        app.session_state["prediction_result"]["saved_count"] = 100
        app.run(timeout=30)
        assert any("already been saved in this dashboard session" in item.value for item in app.info)
    finally:
        cleanup_result_file(result_path)
        cleanup_result_file(result_path.with_suffix(".zip"))


def test_dashboard_sections_render_without_saved_predictions(monkeypatch, tmp_path):
    database_path = tmp_path / "dashboard-sections.db"
    monkeypatch.setenv("SENTINELAI_DB_PATH", str(database_path))
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path)).run(timeout=30)

    for page in (
        "Live Traffic Monitor",
        "Threat Intelligence",
        "Prediction Results",
        "Explainable AI Lab",
        "Alert Management",
        "Model Performance",
        "Settings & About",
    ):
        app.radio[0].set_value(page)
        app.run(timeout=30)
        assert not app.exception, f"Dashboard page failed to render: {page}"


@pytest.mark.skipif(
    not Path("models/sentinelai_best_model.joblib").exists()
    or not Path(
        "data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
    ).exists(),
    reason="Saved model or actual CICIDS2017 CSV is unavailable.",
)
def test_existing_prediction_and_shap_pipeline_integrate_on_actual_flow():
    from src.prediction import load_model, predict_batch

    model = load_model()
    record = pd.read_csv(
        "data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
        nrows=1,
    )
    prediction = predict_batch(record, model=model, batch_size=1)
    explanation = ShapExplainer(
        model=model,
        max_rows=1,
        top_features=5,
    ).explain_record(record)

    assert prediction.successful_predictions == 1
    assert explanation["predicted_class"] == prediction.frame.loc[
        0, "sentinelai_predicted_class"
    ]
    assert len(explanation["top_features"]) == 5
    assert all(item["feature"] in model.named_steps["preprocessor"].feature_names_in_
               for item in explanation["top_features"])
