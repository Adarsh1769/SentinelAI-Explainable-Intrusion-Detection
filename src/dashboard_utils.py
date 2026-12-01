"""Small, testable helpers used by the Streamlit dashboard."""

from __future__ import annotations

from itertools import islice
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Iterable, Mapping
import zipfile

import pandas as pd

from src.database import (
    BatchSaveResult,
    initialize_database,
    save_batch_prediction_result,
    save_predictions,
)

RESULTS_DIRECTORY = Path(tempfile.gettempdir()) / "sentinelai-dashboard-results"
RESULT_FILE_PREFIX = "sentinelai-results-"
RESULT_PAGE_SIZE = 100
MAX_COMPRESSED_DOWNLOAD_BYTES = 50 * 1024 * 1024
AGGREGATE_COLUMNS = {
    "class_counts": "sentinelai_predicted_class",
    "status_counts": "sentinelai_status",
    "severity_counts": "sentinelai_severity",
}


class DashboardInputError(ValueError):
    """Raised when an uploaded file cannot be safely used by the dashboard."""


def validate_uploaded_csv(
    source: Any,
    required_features: Iterable[str],
) -> dict[str, list[str]]:
    """Validate a CSV header and report missing model features and extra columns."""
    try:
        header = pd.read_csv(source, nrows=0)
    except (
        OSError,
        UnicodeDecodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        ValueError,
    ) as exc:
        raise DashboardInputError(
            "The upload is not a readable CSV file. Check its encoding and format."
        ) from exc

    columns = [
        str(column).strip().lstrip("\ufeff")
        for column in header.columns
    ]
    if not columns:
        raise DashboardInputError("The uploaded CSV has no column headers.")
    duplicates = sorted({name for name in columns if columns.count(name) > 1})
    if duplicates:
        raise DashboardInputError(
            "The CSV has duplicate column names after whitespace normalization: "
            + ", ".join(duplicates)
        )

    required = list(required_features)
    missing = [feature for feature in required if feature not in columns]
    if missing:
        raise DashboardInputError(
            f"The CSV is missing {len(missing)} required model feature(s): "
            + ", ".join(missing)
        )
    required_set = set(required)
    return {
        "columns": columns,
        "missing_features": [],
        "extra_columns": [name for name in columns if name not in required_set],
    }


def export_results_csv(frame: pd.DataFrame) -> bytes:
    """Serialize prediction results without changing the displayed result frame."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Prediction results must be a pandas DataFrame.")
    return frame.to_csv(index=False).encode("utf-8-sig")


def create_result_file() -> Path:
    """Create an app-owned server-side CSV file and prune expired outputs."""
    RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    cleanup_stale_result_files()
    handle, name = tempfile.mkstemp(
        prefix=RESULT_FILE_PREFIX,
        suffix=".csv",
        dir=RESULTS_DIRECTORY,
    )
    os.close(handle)
    return Path(name)


def cleanup_result_file(path: str | Path | None) -> None:
    """Remove only a specifically named SentinelAI result file."""
    if path is None:
        return
    candidate = Path(path).resolve()
    root = RESULTS_DIRECTORY.resolve()
    if (
        candidate.parent != root
        or not candidate.name.startswith(RESULT_FILE_PREFIX)
        or candidate.suffix.lower() not in {".csv", ".zip"}
    ):
        raise ValueError("Refusing to delete a file outside the dashboard result area.")
    candidate.unlink(missing_ok=True)


def cleanup_stale_result_files(max_age_seconds: int = 24 * 60 * 60) -> int:
    """Delete expired result files created by this dashboard, never other temp files."""
    if max_age_seconds < 0:
        raise ValueError("max_age_seconds must be zero or greater.")
    if not RESULTS_DIRECTORY.exists():
        return 0
    cutoff = time.time() - max_age_seconds
    removed = 0
    for candidate in RESULTS_DIRECTORY.glob(f"{RESULT_FILE_PREFIX}*"):
        if candidate.suffix.lower() not in {".csv", ".zip"} or not candidate.is_file():
            continue
        if candidate.stat().st_mtime < cutoff:
            cleanup_result_file(candidate)
            removed += 1
    return removed


def append_prediction_batch(path: str | Path, frame: pd.DataFrame) -> None:
    """Append one completed prediction batch while preserving all source columns."""
    destination = Path(path).resolve()
    if destination.parent != RESULTS_DIRECTORY.resolve():
        raise ValueError("Prediction results must be written to the dashboard result area.")
    if not destination.name.startswith(RESULT_FILE_PREFIX) or destination.suffix != ".csv":
        raise ValueError("Invalid dashboard result filename.")
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Prediction batch must be a pandas DataFrame.")
    write_header = not destination.exists() or destination.stat().st_size == 0
    frame.to_csv(
        destination,
        mode="w" if write_header else "a",
        header=write_header,
        index=False,
        encoding="utf-8-sig" if write_header else "utf-8",
    )


def empty_result_aggregates() -> dict[str, dict[str, int]]:
    return {key: {} for key in AGGREGATE_COLUMNS}


def update_result_aggregates(
    aggregates: dict[str, dict[str, int]],
    frame: pd.DataFrame,
) -> None:
    """Merge actual per-batch prediction counts into bounded summary dictionaries."""
    for aggregate_name, column in AGGREGATE_COLUMNS.items():
        if column not in frame.columns:
            continue
        counts = frame[column].dropna().astype(str).value_counts()
        destination = aggregates.setdefault(aggregate_name, {})
        for value, count in counts.items():
            destination[value] = destination.get(value, 0) + int(count)


def read_result_page(
    path: str | Path,
    page_number: int,
    page_size: int = RESULT_PAGE_SIZE,
    *,
    statuses: Iterable[str] | None = None,
    predicted_classes: Iterable[str] | None = None,
    severities: Iterable[str] | None = None,
    total_rows: int | None = None,
) -> tuple[pd.DataFrame, int]:
    """Return one bounded page from disk and total matching row count.

    Filters are applied while streaming chunks from disk; only the requested
    page is retained in memory. The returned DataFrame index is the original
    zero-based row position in the complete result file.
    """
    if page_number < 0:
        raise ValueError("page_number must be zero or greater.")
    if page_size < 1:
        raise ValueError("page_size must be at least one.")
    source = _validate_result_path(path, suffix=".csv")
    status_filter = set(statuses) if statuses is not None else None
    class_filter = set(predicted_classes) if predicted_classes is not None else None
    severity_filter = set(severities) if severities is not None else None
    page_start = page_number * page_size
    if (
        status_filter is None
        and class_filter is None
        and severity_filter is None
    ):
        try:
            with pd.read_csv(source, chunksize=page_size) as chunks:
                page = next(
                    islice(chunks, page_number, page_number + 1),
                    pd.DataFrame(),
                )
        except (
            OSError,
            UnicodeDecodeError,
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
        ) as exc:
            raise DashboardInputError("Unable to read stored prediction results.") from exc
        if not page.empty:
            page.index = range(page_start, page_start + len(page))
        return page, total_rows if total_rows is not None else page_start + len(page)

    matching_count = 0
    source_offset = 0
    pages: list[pd.DataFrame] = []
    try:
        with pd.read_csv(source, chunksize=max(page_size, 5_000)) as chunks:
            for chunk in chunks:
                chunk.index = range(source_offset, source_offset + len(chunk))
                source_offset += len(chunk)
                mask = pd.Series(True, index=chunk.index)
                for values, column in (
                    (status_filter, "sentinelai_status"),
                    (class_filter, "sentinelai_predicted_class"),
                    (severity_filter, "sentinelai_severity"),
                ):
                    if values is not None:
                        mask &= chunk[column].isin(values)
                selected = chunk.loc[mask]
                selected_start = matching_count
                selected_end = selected_start + len(selected)
                requested_start = page_start
                requested_end = page_start + page_size
                overlap_start = max(selected_start, requested_start)
                overlap_end = min(selected_end, requested_end)
                if overlap_start < overlap_end:
                    pages.append(
                        selected.iloc[
                            overlap_start - selected_start : overlap_end - selected_start
                        ]
                    )
                matching_count = selected_end
    except (OSError, UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise DashboardInputError("Unable to read stored prediction results.") from exc

    if pages:
        page = pd.concat(pages)
    else:
        page = pd.DataFrame()
    return page, matching_count


def create_compressed_export(path: str | Path) -> tuple[Path, int]:
    """Stream a CSV into a ZIP archive and return its path and compressed size."""
    source = _validate_result_path(path, suffix=".csv")
    archive = source.with_suffix(".zip")
    try:
        with zipfile.ZipFile(
            archive,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=6,
        ) as zipped:
            zipped.write(source, arcname=source.name)
    except (OSError, zipfile.BadZipFile) as exc:
        raise DashboardInputError("Unable to prepare the compressed results export.") from exc
    return archive, archive.stat().st_size


def save_result_file_if_confirmed(
    path: str | Path,
    database_path: str | Path,
    *,
    confirmed: bool,
    max_records: int | None = None,
    source_file: str | None = None,
    ignored_columns: Iterable[str] = (),
    explanation_summaries: Mapping[int, str] | None = None,
    chunksize: int = 5_000,
) -> BatchSaveResult | None:
    """Stream selected successful rows from a result CSV after confirmation."""
    if not confirmed:
        return None
    if chunksize < 1:
        raise ValueError("chunksize must be at least one.")
    if max_records is not None and (
        type(max_records) is not int or max_records < 1
    ):
        raise DashboardInputError("The save limit must be a positive whole number.")
    source = _validate_result_path(path, suffix=".csv")
    ignored = set(ignored_columns)
    initialize_database(database_path)

    def predictions():
        row_offset = 0
        successful_rows_seen = 0
        try:
            with pd.read_csv(source, chunksize=chunksize) as chunks:
                for chunk in chunks:
                    for _, row in chunk.iterrows():
                        row_index = row_offset
                        row_offset += 1
                        status = str(
                            _python_value(row.get("sentinelai_status")) or ""
                        ).strip().lower()
                        prediction_error = _python_value(
                            row.get("sentinelai_error")
                        )
                        is_failed = status == "error" or bool(prediction_error)
                        if status in {"benign", "malicious"} and not is_failed:
                            successful_rows_seen += 1
                            if (
                                max_records is not None
                                and successful_rows_seen > max_records
                            ):
                                continue

                        output_fields = {
                            "sentinelai_timestamp_utc",
                            "sentinelai_predicted_class",
                            "sentinelai_status",
                            "sentinelai_confidence",
                            "sentinelai_severity",
                            "sentinelai_error",
                            "sentinelai_severity_score",
                            "sentinelai_probabilities",
                        }
                        metadata = {
                            str(key): _python_value(value)
                            for key, value in row.items()
                            if key not in output_fields
                            and key not in ignored
                            and not str(key).startswith("sentinelai_")
                        }
                        prediction = {
                            "timestamp": _python_value(row.get("sentinelai_timestamp_utc")),
                            "predicted_class": _python_value(
                                row.get("sentinelai_predicted_class")
                            ),
                            "status": status,
                            "confidence": _python_value(
                                row.get("sentinelai_confidence")
                            ),
                            "severity": _python_value(row.get("sentinelai_severity")),
                            "prediction_error": prediction_error,
                            "input_features": metadata,
                        }
                        if explanation_summaries and row_index in explanation_summaries:
                            prediction["explanation_summary"] = explanation_summaries[
                                row_index
                            ]
                        yield prediction
        except (
            OSError,
            UnicodeDecodeError,
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
        ) as exc:
            raise DashboardInputError(
                "Unable to read stored prediction results for alert saving."
            ) from exc
        if max_records is not None and successful_rows_seen < max_records:
            raise DashboardInputError(
                f"The requested save limit is {max_records}, but the results file "
                f"contains only {successful_rows_seen} successful predictions."
            )

    return save_predictions(
        predictions(),
        database_path=database_path,
        source_file=source_file,
        collect_ids=False,
    )


def _python_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def _validate_result_path(path: str | Path, *, suffix: str) -> Path:
    candidate = Path(path).resolve()
    if (
        candidate.parent != RESULTS_DIRECTORY.resolve()
        or not candidate.name.startswith(RESULT_FILE_PREFIX)
        or candidate.suffix.lower() != suffix
        or not candidate.is_file()
    ):
        raise ValueError("Invalid or missing SentinelAI dashboard result file.")
    return candidate


def save_results_if_confirmed(
    batch_result: Any,
    database_path: str | Path,
    *,
    confirmed: bool,
    source_file: str | None = None,
    explanation_summaries: Mapping[int, str] | None = None,
) -> BatchSaveResult | None:
    """Persist successful rows only after an explicit user confirmation."""
    if not confirmed:
        return None
    return save_batch_prediction_result(
        batch_result,
        database_path=database_path,
        source_file=source_file,
        explanation_summaries=explanation_summaries,
    )
