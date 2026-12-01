import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from src.database import (
    DatabaseError,
    count_alerts,
    delete_alert,
    get_alert,
    get_alerts,
    initialize_database,
    save_batch_prediction_result,
    save_prediction,
    save_predictions,
)
from config.config import DATA_DIR, PROJECT_ROOT, resolve_database_path


@pytest.fixture
def database_path(tmp_path):
    return tmp_path / "test_sentinelai.db"


def prediction(
    predicted_class="DDoS",
    status="malicious",
    severity="CRITICAL",
    timestamp="2026-12-01T04:00:00+00:00",
    confidence=0.93,
):
    return {
        "timestamp": timestamp,
        "predicted_class": predicted_class,
        "status": status,
        "confidence": confidence,
        "severity": severity,
        "input_features": {"Destination Port": 80, "Flow Duration": 12.5},
    }


def test_initialize_creates_table_and_indexes(database_path):
    initialize_database(database_path)

    with sqlite3.connect(database_path) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        indexes = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            )
        }

    assert "alerts" in tables
    assert "idx_alerts_timestamp" in indexes
    assert "idx_alerts_severity" in indexes
    assert "idx_alerts_predicted_class" in indexes
    assert "idx_alerts_status" in indexes


def test_database_path_defaults_to_absolute_project_data_location(monkeypatch, tmp_path):
    monkeypatch.delenv("SENTINELAI_DB_PATH", raising=False)
    monkeypatch.chdir(tmp_path)

    assert resolve_database_path() == (DATA_DIR / "sentinelai.db").resolve()
    assert resolve_database_path().is_absolute()
    assert PROJECT_ROOT in resolve_database_path().parents


def test_empty_database_override_uses_default_and_relative_override_uses_project_root(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setenv("SENTINELAI_DB_PATH", "   ")
    monkeypatch.chdir(tmp_path)

    assert resolve_database_path() == (DATA_DIR / "sentinelai.db").resolve()
    assert resolve_database_path("data\\alerts.sqlite") == (
        PROJECT_ROOT / "data" / "alerts.sqlite"
    ).resolve()


def test_database_initialization_creates_parent_and_preserves_existing_records(tmp_path):
    database_path = tmp_path / "created" / "nested" / "alerts.db"
    initialize_database(database_path)
    existing_id = save_prediction(prediction(), database_path=database_path)

    initialize_database(database_path)
    new_id = save_prediction(
        prediction(predicted_class="PortScan", severity="HIGH"),
        database_path=database_path,
    )

    records = get_alerts(database_path, limit=10)
    assert database_path.is_file()
    assert {record["id"] for record in records} == {existing_id, new_id}


def test_database_initialization_reports_underlying_path_error(tmp_path):
    parent_file = tmp_path / "not-a-directory"
    parent_file.write_text("existing", encoding="utf-8")

    with pytest.raises(DatabaseError, match="Unable to create database directory") as error:
        initialize_database(parent_file / "alerts.db")

    assert isinstance(error.value.__cause__, FileExistsError)


def test_save_and_retrieve_one_alert_with_optional_metadata(database_path):
    alert_id = save_prediction(
        prediction(),
        database_path=database_path,
        source_file="flows.csv",
        explanation_summary="Destination Port contributed toward DDoS.",
    )

    stored = get_alert(alert_id, database_path)

    assert stored["id"] == alert_id
    assert stored["timestamp"] == "2026-12-01T04:00:00+00:00"
    assert stored["predicted_class"] == "DDoS"
    assert stored["confidence"] == pytest.approx(0.93)
    assert stored["status"] == "malicious"
    assert stored["severity"] == "CRITICAL"
    assert stored["source_file"] == "flows.csv"
    assert stored["record_metadata"] == {
        "Destination Port": 80,
        "Flow Duration": 12.5,
    }
    assert stored["explanation_summary"] == "Destination Port contributed toward DDoS."


def test_timestamp_is_normalized_to_utc(database_path):
    alert_id = save_prediction(
        prediction(timestamp="2026-12-01T09:30:00+05:30"),
        database_path=database_path,
    )

    assert get_alert(alert_id, database_path)["timestamp"] == "2026-12-01T04:00:00+00:00"


def test_batch_insert_skips_failed_predictions_and_is_persistent(database_path):
    result = save_predictions(
        [
            prediction(),
            {
                "status": "error",
                "predicted_class": None,
                "prediction_error": "invalid numeric input",
            },
            prediction(
                "BENIGN",
                "benign",
                "LOW",
                timestamp="2026-12-01T05:00:00+00:00",
                confidence=0.8,
            ),
        ],
        database_path=database_path,
        source_file="batch.csv",
    )

    assert result.saved_count == 2
    assert result.skipped_count == 1
    assert len(result.alert_ids) == 2
    # Each retrieval opens and closes a fresh SQLite connection.
    assert get_alert(result.alert_ids[0], database_path)["source_file"] == "batch.csv"
    assert len(get_alerts(database_path)) == 2


def test_batch_prediction_result_adapter_skips_failed_rows(database_path):
    from src.prediction import BatchPredictionResult, OUTPUT_COLUMNS

    frame = pd.DataFrame(
        {
            OUTPUT_COLUMNS["timestamp"]: [
                "2026-12-01T04:00:00+00:00",
                "2026-12-01T04:01:00+00:00",
            ],
            OUTPUT_COLUMNS["predicted_class"]: ["BENIGN", None],
            OUTPUT_COLUMNS["status"]: ["benign", "error"],
            OUTPUT_COLUMNS["confidence"]: [0.98, None],
            OUTPUT_COLUMNS["severity"]: ["LOW", None],
            OUTPUT_COLUMNS["severity_score"]: [0, None],
            OUTPUT_COLUMNS["error"]: [None, "bad row"],
            "Destination Port": [443, 80],
            "source_ip": ["192.0.2.1", "192.0.2.2"],
        }
    )
    batch = BatchPredictionResult(
        frame=frame,
        processed_records=2,
        successful_predictions=1,
        prediction_failures=1,
        ignored_columns=["source_ip"],
    )

    saved = save_batch_prediction_result(
        batch,
        database_path=database_path,
        source_file="uploaded.csv",
    )

    assert saved.saved_count == 1
    assert saved.skipped_count == 1
    record = get_alert(saved.alert_ids[0], database_path)
    assert record["status"] == "benign"
    assert record["record_metadata"] == {"Destination Port": 443}


def test_get_alerts_pagination_and_filters(database_path):
    save_predictions(
        [
            prediction(timestamp="2026-12-01T01:00:00+00:00"),
            prediction(
                "PortScan",
                "malicious",
                "HIGH",
                timestamp="2026-12-01T02:00:00+00:00",
            ),
            prediction(
                "BENIGN",
                "benign",
                "LOW",
                timestamp="2026-12-02T03:00:00+00:00",
            ),
            prediction(
                "DDoS",
                "malicious",
                "CRITICAL",
                timestamp="2026-12-03T03:00:00+00:00",
            ),
        ],
        database_path=database_path,
    )

    page = get_alerts(database_path, limit=2, offset=1)
    assert len(page) == 2
    assert page[0]["timestamp"] > page[1]["timestamp"]

    assert len(get_alerts(database_path, severity="critical")) == 2
    assert len(get_alerts(database_path, predicted_class="PortScan")) == 1
    assert len(get_alerts(database_path, status="benign")) == 1
    assert len(
        get_alerts(
            database_path,
            start_date="2026-12-01T00:00:00+00:00",
            end_date="2026-12-02T23:59:59+00:00",
        )
    ) == 3


def test_parameterized_class_filter_does_not_execute_sql(database_path):
    save_prediction(prediction(), database_path=database_path)

    assert get_alerts(database_path, predicted_class="' OR 1=1 --") == []
    assert len(get_alerts(database_path)) == 1


def test_count_alerts_by_severity_and_status(database_path):
    save_predictions(
        [
            prediction(),
            prediction(
                "DDoS",
                "malicious",
                "CRITICAL",
                timestamp="2026-12-01T04:02:00+00:00",
            ),
            prediction("BENIGN", "benign", "LOW"),
        ],
        database_path=database_path,
    )

    counts = count_alerts(database_path)

    assert counts["total"] == 3
    assert counts["by_severity_and_status"]["CRITICAL"]["malicious"] == 2
    assert counts["by_severity_and_status"]["LOW"]["benign"] == 1
    assert counts["by_severity_and_status"]["HIGH"]["malicious"] == 0


def test_delete_alert_validates_id_and_reports_missing(database_path):
    alert_id = save_prediction(prediction(), database_path=database_path)

    assert delete_alert(alert_id, database_path) is True
    assert get_alert(alert_id, database_path) is None
    assert delete_alert(alert_id, database_path) is False
    with pytest.raises(ValueError):
        delete_alert(" ", database_path)


@pytest.mark.parametrize(
    "invalid",
    [
        prediction(status="unknown"),
        prediction(severity="URGENT"),
        prediction(confidence=1.5),
        prediction(predicted_class=" "),
        {**prediction(), "timestamp": "not a timestamp"},
    ],
)
def test_invalid_alert_data_is_rejected(database_path, invalid):
    with pytest.raises(DatabaseError, match="Invalid prediction data"):
        save_prediction(invalid, database_path=database_path)
    assert get_alerts(database_path) == []


def test_failed_single_prediction_is_never_stored(database_path):
    with pytest.raises(DatabaseError, match="Failed predictions"):
        save_prediction(
            {
                "status": "error",
                "prediction_error": "invalid row",
            },
            database_path=database_path,
        )
    assert count_alerts(database_path)["total"] == 0


def test_invalid_batch_rolls_back_without_partial_insert(database_path):
    valid = prediction()
    invalid = prediction(confidence=-0.1)

    with pytest.raises(DatabaseError, match="nothing was saved"):
        save_predictions([valid, invalid], database_path=database_path)

    assert count_alerts(database_path)["total"] == 0


def test_streamed_batch_rolls_back_rows_already_flushed_to_sqlite(database_path):
    valid = prediction()
    invalid = prediction(confidence=-0.1)

    def predictions():
        for _ in range(1_000):
            yield valid
        yield invalid

    with pytest.raises(DatabaseError, match="nothing was saved"):
        save_predictions(predictions(), database_path=database_path)

    assert count_alerts(database_path)["total"] == 0


def test_sqlite_transaction_rolls_back_failed_executemany(database_path):
    initialize_database(database_path)
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """
            CREATE TRIGGER reject_test_category
            BEFORE INSERT ON alerts
            WHEN NEW.predicted_class = 'RejectMe'
            BEGIN
                SELECT RAISE(ABORT, 'triggered test rollback');
            END
            """
        )

    with pytest.raises(DatabaseError, match="triggered test rollback"):
        save_predictions(
            [prediction(), prediction(predicted_class="RejectMe")],
            database_path=database_path,
        )
    assert count_alerts(database_path)["total"] == 0


def test_date_range_validation_and_pagination_bounds(database_path):
    with pytest.raises(ValueError, match="earlier"):
        get_alerts(
            database_path,
            start_date="2026-12-02T00:00:00+00:00",
            end_date="2026-12-01T00:00:00+00:00",
        )
    with pytest.raises(ValueError, match="limit"):
        get_alerts(database_path, limit=1000)
    with pytest.raises(ValueError, match="offset"):
        get_alerts(database_path, offset=-1)


@pytest.mark.skipif(
    not Path("models/sentinelai_best_model.joblib").exists()
    or not Path("data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv").exists(),
    reason="Saved model or CICIDS2017 sample CSV unavailable.",
)
def test_actual_phase4_prediction_can_be_saved(database_path):
    from src.data_loader import load_csv
    from src.prediction import load_model, predict_record

    model = load_model()
    actual_flow = load_csv(
        "data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
    ).iloc[[0]]
    prediction_result = predict_record(actual_flow, model=model)

    alert_id = save_prediction(
        prediction_result,
        database_path=database_path,
        source_file="Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    )
    stored = get_alert(alert_id, database_path)

    assert stored["predicted_class"] == prediction_result["predicted_class"]
    assert stored["status"] == prediction_result["status"]
    assert stored["severity"] == prediction_result["severity"]
    assert stored["record_metadata"] == prediction_result["input_features"]
