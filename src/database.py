"""SQLite persistence for model predictions and security triage alerts."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
from typing import Any, Iterable, Iterator, Mapping
from uuid import uuid4

import numpy as np

from config.config import DATABASE_PATH, resolve_database_path

VALID_STATUSES = {"benign", "malicious"}
VALID_SEVERITIES = {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
DEFAULT_PAGE_SIZE = 50
MAX_PAGE_SIZE = 500


class DatabaseError(RuntimeError):
    """Raised when SentinelAI cannot safely persist or retrieve alert data."""


@dataclass(frozen=True)
class BatchSaveResult:
    alert_ids: list[str]
    saved_count: int
    skipped_count: int


@contextmanager
def _connection(database_path: str | Path = DATABASE_PATH) -> Iterator[sqlite3.Connection]:
    resolved_database_path: str | Path
    if str(database_path) == ":memory:":
        resolved_database_path = ":memory:"
        path = Path(".")
    else:
        resolved_database_path = resolve_database_path(database_path)
        path = Path(resolved_database_path)
    if resolved_database_path != ":memory:":
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise DatabaseError(
                f"Unable to create database directory '{path.parent}': {exc}"
            ) from exc

    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite3.connect(str(resolved_database_path), timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        alerts_table = connection.execute(
            """
            SELECT 1 FROM sqlite_master
            WHERE type = 'table' AND name = 'alerts'
            """
        ).fetchone()
        if alerts_table is None:
            _create_schema(connection)
        yield connection
        connection.commit()
    except BaseException as exc:
        if connection is not None:
            connection.rollback()
        if isinstance(exc, (sqlite3.Error, OSError)):
            raise DatabaseError(f"Database operation failed: {exc}") from exc
        raise
    finally:
        if connection is not None:
            connection.close()


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS alerts (
            id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            predicted_class TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('benign', 'malicious')),
            confidence REAL,
            severity TEXT NOT NULL CHECK (
                severity IN ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL')
            ),
            source_file TEXT,
            record_metadata TEXT,
            explanation_summary TEXT,
            CHECK (confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0))
        );
        CREATE INDEX IF NOT EXISTS idx_alerts_timestamp ON alerts(timestamp);
        CREATE INDEX IF NOT EXISTS idx_alerts_severity ON alerts(severity);
        CREATE INDEX IF NOT EXISTS idx_alerts_predicted_class ON alerts(predicted_class);
        CREATE INDEX IF NOT EXISTS idx_alerts_status ON alerts(status);
        CREATE INDEX IF NOT EXISTS idx_alerts_status_severity_timestamp
            ON alerts(status, severity, timestamp);
        """
    )


def initialize_database(database_path: str | Path = DATABASE_PATH) -> None:
    """Create the database file, alerts table, and indexes if needed."""
    with _connection(database_path) as connection:
        _create_schema(connection)


def _json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, datetime):
        return _utc_timestamp(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _utc_timestamp(value: Any) -> str:
    if value is None or value == "":
        return datetime.now(timezone.utc).isoformat()
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"Invalid prediction timestamp '{value}'.") from exc
    else:
        raise ValueError("Prediction timestamp must be an ISO string or datetime.")
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat()


def _normalize_prediction(
    prediction: Mapping[str, Any],
    source_file: str | None = None,
    explanation_summary: str | None = None,
    record_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Validate a Phase 4 output; return None for an explicit failed prediction."""
    status = str(prediction.get("status", "")).strip().lower()
    if status == "error" or prediction.get("prediction_error"):
        return None
    if status not in VALID_STATUSES:
        raise ValueError("Prediction status must be 'benign' or 'malicious'.")

    predicted_class = prediction.get("predicted_class")
    if not isinstance(predicted_class, str) or not predicted_class.strip():
        raise ValueError("A non-empty predicted_class is required.")
    severity = str(prediction.get("severity", "")).strip().upper()
    if severity not in VALID_SEVERITIES:
        raise ValueError(
            "Severity must be one of LOW, MEDIUM, HIGH, or CRITICAL."
        )

    confidence = prediction.get("confidence")
    if confidence is not None:
        confidence = float(confidence)
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("Confidence must be a finite value between 0 and 1.")

    if record_metadata is None:
        record_metadata = prediction.get("input_features")
    if record_metadata is not None and not isinstance(record_metadata, Mapping):
        raise ValueError("record_metadata must be a mapping when provided.")

    summary = explanation_summary
    if summary is None:
        summary = prediction.get("explanation_summary")
    if summary is not None and not isinstance(summary, str):
        raise ValueError("explanation_summary must be text when provided.")

    safe_metadata = _json_value(record_metadata) if record_metadata is not None else None
    return {
        "id": str(uuid4()),
        "timestamp": _utc_timestamp(prediction.get("timestamp")),
        "predicted_class": predicted_class.strip(),
        "status": status,
        "confidence": confidence,
        "severity": severity,
        "source_file": source_file or prediction.get("source_file"),
        "record_metadata": (
            json.dumps(safe_metadata, ensure_ascii=False, allow_nan=False)
            if safe_metadata is not None
            else None
        ),
        "explanation_summary": summary,
    }


def save_prediction(
    prediction: Mapping[str, Any],
    database_path: str | Path = DATABASE_PATH,
    source_file: str | None = None,
    explanation_summary: str | None = None,
    record_metadata: Mapping[str, Any] | None = None,
) -> str:
    """Persist one successful prediction explicitly and return its alert ID."""
    try:
        row = _normalize_prediction(
            prediction,
            source_file=source_file,
            explanation_summary=explanation_summary,
            record_metadata=record_metadata,
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise DatabaseError(f"Invalid prediction data: {exc}") from exc
    if row is None:
        raise DatabaseError("Failed predictions cannot be stored as alerts.")

    with _connection(database_path) as connection:
        connection.execute(
            """
            INSERT INTO alerts (
                id, timestamp, predicted_class, status, confidence, severity,
                source_file, record_metadata, explanation_summary
            ) VALUES (
                :id, :timestamp, :predicted_class, :status, :confidence, :severity,
                :source_file, :record_metadata, :explanation_summary
            )
            """,
            row,
        )
    return row["id"]


def save_predictions(
    predictions: Iterable[Mapping[str, Any]],
    database_path: str | Path = DATABASE_PATH,
    source_file: str | None = None,
    *,
    collect_ids: bool = True,
) -> BatchSaveResult:
    """Atomically stream successful predictions; skip explicit failed rows.

    Bounded insert buffers keep large batches memory-conscious. Any invalid
    prediction or insertion error rolls back all inserts in the transaction.
    Set collect_ids=False when callers only need the saved/skipped counts.
    """
    normalized_rows: list[dict[str, Any]] = []
    alert_ids: list[str] = []
    skipped_count = 0
    saved_count = 0
    insert_sql = """
        INSERT INTO alerts (
            id, timestamp, predicted_class, status, confidence, severity,
            source_file, record_metadata, explanation_summary
        ) VALUES (
            :id, :timestamp, :predicted_class, :status, :confidence,
            :severity, :source_file, :record_metadata, :explanation_summary
        )
    """
    with _connection(database_path) as connection:
        for prediction in predictions:
            try:
                row = _normalize_prediction(prediction, source_file=source_file)
            except (TypeError, ValueError, OverflowError) as exc:
                raise DatabaseError(
                    f"Invalid batch prediction data; nothing was saved: {exc}"
                ) from exc
            if row is None:
                skipped_count += 1
                continue
            if collect_ids:
                alert_ids.append(row["id"])
            normalized_rows.append(row)
            if len(normalized_rows) >= 1_000:
                connection.executemany(insert_sql, normalized_rows)
                saved_count += len(normalized_rows)
                normalized_rows.clear()

        if normalized_rows:
            connection.executemany(insert_sql, normalized_rows)
            saved_count += len(normalized_rows)

    return BatchSaveResult(
        alert_ids=alert_ids,
        saved_count=saved_count,
        skipped_count=skipped_count,
    )


def save_batch_prediction_result(
    batch_result: Any,
    database_path: str | Path = DATABASE_PATH,
    source_file: str | None = None,
    explanation_summaries: Mapping[int, str] | None = None,
) -> BatchSaveResult:
    """Persist a Phase 4 batch explicitly, with only generated explanations."""
    if not hasattr(batch_result, "frame") or not hasattr(batch_result, "processed_records"):
        raise DatabaseError("Expected a Phase 4 BatchPredictionResult.")
    frame = batch_result.frame
    required_columns = {
        "sentinelai_timestamp_utc",
        "sentinelai_predicted_class",
        "sentinelai_status",
        "sentinelai_confidence",
        "sentinelai_severity",
    }
    missing = required_columns - set(frame.columns)
    if missing:
        raise DatabaseError(
            f"Batch prediction result is missing output columns: {', '.join(sorted(missing))}"
        )

    predictions = []
    for row_index, (_, row) in enumerate(frame.iterrows()):
        status = row["sentinelai_status"]
        prediction_error = row.get("sentinelai_error")
        prediction = {
            "timestamp": row["sentinelai_timestamp_utc"],
            "predicted_class": row["sentinelai_predicted_class"],
            "status": status,
            "confidence": row["sentinelai_confidence"],
            "severity": row["sentinelai_severity"],
            "prediction_error": prediction_error,
            "input_features": _extract_batch_features(
                row,
                required_columns,
                set(batch_result.ignored_columns),
            ),
        }
        if explanation_summaries is not None and row_index in explanation_summaries:
            prediction["explanation_summary"] = explanation_summaries[row_index]
        predictions.append(prediction)
    return save_predictions(
        predictions,
        database_path=database_path,
        source_file=source_file,
    )


def _extract_batch_features(
    row: Mapping[str, Any],
    output_columns: set[str],
    ignored_columns: set[str],
) -> dict[str, Any]:
    prefixes = ("sentinelai_",)
    return {
        str(key): _json_value(value)
        for key, value in row.items()
        if key not in output_columns
        and str(key) not in ignored_columns
        and key not in {
            "sentinelai_severity_score",
            "sentinelai_probabilities",
        }
        and not str(key).startswith(prefixes)
    }


def get_alerts(
    database_path: str | Path = DATABASE_PATH,
    *,
    limit: int = DEFAULT_PAGE_SIZE,
    offset: int = 0,
    severity: str | None = None,
    predicted_class: str | None = None,
    status: str | None = None,
    start_date: str | datetime | None = None,
    end_date: str | datetime | None = None,
) -> list[dict[str, Any]]:
    """Retrieve alerts using safe filters and bounded pagination."""
    if not 1 <= limit <= MAX_PAGE_SIZE:
        raise ValueError(f"limit must be between 1 and {MAX_PAGE_SIZE}.")
    if offset < 0:
        raise ValueError("offset must be zero or greater.")

    clauses: list[str] = []
    parameters: list[Any] = []
    if severity is not None:
        severity = severity.strip().upper()
        if severity not in VALID_SEVERITIES:
            raise ValueError(f"Unsupported severity filter: {severity}")
        clauses.append("severity = ?")
        parameters.append(severity)
    if predicted_class is not None:
        if not predicted_class.strip():
            raise ValueError("predicted_class filter cannot be empty.")
        clauses.append("predicted_class = ?")
        parameters.append(predicted_class.strip())
    if status is not None:
        status = status.strip().lower()
        if status not in VALID_STATUSES:
            raise ValueError(f"Unsupported status filter: {status}")
        clauses.append("status = ?")
        parameters.append(status)
    if start_date is not None:
        clauses.append("timestamp >= ?")
        parameters.append(_filter_timestamp(start_date))
    if end_date is not None:
        clauses.append("timestamp <= ?")
        parameters.append(_filter_timestamp(end_date))
    if start_date is not None and end_date is not None:
        if _filter_timestamp(start_date) > _filter_timestamp(end_date):
            raise ValueError("start_date must be earlier than or equal to end_date.")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = (
        "SELECT id, timestamp, predicted_class, status, confidence, severity, "
        "source_file, record_metadata, explanation_summary "
        f"FROM alerts {where_sql} ORDER BY timestamp DESC, id LIMIT ? OFFSET ?"
    )
    parameters.extend([limit, offset])

    with _connection(database_path) as connection:
        rows = connection.execute(query, parameters).fetchall()
    return [_decode_alert(row) for row in rows]


def get_alert(
    alert_id: str,
    database_path: str | Path = DATABASE_PATH,
) -> dict[str, Any] | None:
    """Retrieve one alert by its unique ID."""
    if not isinstance(alert_id, str) or not alert_id.strip():
        raise ValueError("alert_id must be a non-empty string.")
    with _connection(database_path) as connection:
        row = connection.execute(
            """
            SELECT id, timestamp, predicted_class, status, confidence, severity,
                   source_file, record_metadata, explanation_summary
            FROM alerts WHERE id = ?
            """,
            (alert_id.strip(),),
        ).fetchone()
    return _decode_alert(row) if row is not None else None


def count_alerts(
    database_path: str | Path = DATABASE_PATH,
) -> dict[str, Any]:
    """Count all stored predictions by severity/status and return total."""
    with _connection(database_path) as connection:
        rows = connection.execute(
            """
            SELECT severity, status, COUNT(*) AS count
            FROM alerts
            GROUP BY severity, status
            """
        ).fetchall()
    counts = {
        severity: {status: 0 for status in sorted(VALID_STATUSES)}
        for severity in sorted(VALID_SEVERITIES)
    }
    total = 0
    for row in rows:
        counts[row["severity"]][row["status"]] = int(row["count"])
        total += int(row["count"])
    return {"total": total, "by_severity_and_status": counts}


def get_predicted_classes(
    database_path: str | Path = DATABASE_PATH,
) -> list[str]:
    """Return all distinct stored prediction labels for history filters."""
    with _connection(database_path) as connection:
        rows = connection.execute(
            "SELECT DISTINCT predicted_class FROM alerts ORDER BY predicted_class"
        ).fetchall()
    return [str(row["predicted_class"]) for row in rows]


def delete_alert(
    alert_id: str,
    database_path: str | Path = DATABASE_PATH,
) -> bool:
    """Delete an alert by ID; return whether exactly one row was removed."""
    if not isinstance(alert_id, str) or not alert_id.strip():
        raise ValueError("alert_id must be a non-empty string.")
    with _connection(database_path) as connection:
        cursor = connection.execute(
            "DELETE FROM alerts WHERE id = ?",
            (alert_id.strip(),),
        )
    return cursor.rowcount == 1


def _filter_timestamp(value: str | datetime) -> str:
    try:
        return _utc_timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid date filter: {exc}") from exc


def _decode_alert(row: sqlite3.Row) -> dict[str, Any]:
    result = dict(row)
    metadata = result["record_metadata"]
    result["record_metadata"] = json.loads(metadata) if metadata is not None else None
    return result
