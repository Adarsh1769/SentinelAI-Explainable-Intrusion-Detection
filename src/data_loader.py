"""Dataset loading and validation utilities.

This module only reads and validates real CSV input. It does not generate
training records or fabricate dataset values.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from config.config import CICIDS2017_LABEL_COLUMN


class DatasetValidationError(ValueError):
    """Raised when a CSV cannot be used safely by SentinelAI."""


def normalize_column_names(frame: pd.DataFrame) -> pd.DataFrame:
    """Strip leading/trailing whitespace and BOM characters from column names."""
    normalized = frame.copy()
    normalized.columns = [str(column).strip().lstrip("\ufeff") for column in normalized.columns]
    if normalized.columns.duplicated().any():
        duplicate_names = sorted(set(normalized.columns[normalized.columns.duplicated()].tolist()))
        raise DatasetValidationError(
            f"Duplicate column names are not supported: {', '.join(duplicate_names)}"
        )
    return normalized


def load_csv(file_path: str | Path) -> pd.DataFrame:
    """Load a CSV and perform basic structural validation."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file was not found: {path}")
    if not path.is_file():
        raise DatasetValidationError(f"Dataset path is not a file: {path}")
    if path.suffix.lower() != ".csv":
        raise DatasetValidationError("Invalid file format. Please upload or provide a .csv file.")

    try:
        frame = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise DatasetValidationError("The CSV file is empty.") from exc
    except (pd.errors.ParserError, UnicodeDecodeError, OSError) as exc:
        raise DatasetValidationError(f"Unable to parse the CSV file: {exc}") from exc

    if frame.empty:
        raise DatasetValidationError("The CSV contains no data records.")
    if len(frame.columns) == 0:
        raise DatasetValidationError("The CSV contains no columns.")

    return normalize_column_names(frame)


def inspect_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Return column, data type, missing count, and missing percentage."""
    if frame.empty:
        raise DatasetValidationError("The dataset is empty.")

    return pd.DataFrame(
        {
            "column": frame.columns,
            "dtype": [str(dtype) for dtype in frame.dtypes],
            "missing_count": frame.isna().sum().values,
            "missing_percent": (frame.isna().mean().values * 100).round(2),
        }
    )


def validate_target_column(
    frame: pd.DataFrame,
    target_column: str,
    minimum_class_count: int = 1,
) -> str:
    """Validate that a configurable target column can support classification."""
    if not target_column or not target_column.strip():
        raise DatasetValidationError("A target/label column is required.")
    target_column = target_column.strip()
    if target_column not in frame.columns:
        available = ", ".join(map(str, frame.columns))
        raise DatasetValidationError(
            f"Target column '{target_column}' was not found. Available columns: {available}"
        )

    labels = frame[target_column].astype("string").str.strip()
    labels = labels[labels.notna() & labels.ne("")]
    if labels.empty:
        raise DatasetValidationError(
            f"Target column '{target_column}' contains no valid labels."
        )
    if labels.nunique(dropna=True) < 2:
        raise DatasetValidationError(
            f"Target column '{target_column}' must contain at least two classes."
        )

    rare_classes = labels.value_counts().loc[lambda counts: counts < minimum_class_count]
    if not rare_classes.empty:
        names = ", ".join(str(name) for name in rare_classes.index)
        raise DatasetValidationError(
            f"The target column has classes with fewer than {minimum_class_count} records: {names}"
        )
    return target_column


def clean_dataset(
    frame: pd.DataFrame,
    target_column: str,
    drop_duplicates: bool = True,
    copy: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Clean labels and feature infinities without changing the source frame by default."""
    target_column = validate_target_column(frame, target_column)
    cleaned = frame.copy() if copy else frame
    original_rows = len(cleaned)

    labels = cleaned[target_column].astype("string").str.strip()
    valid_labels = labels.notna() & labels.ne("")
    rows_with_missing_labels = int((~valid_labels).sum())
    if rows_with_missing_labels:
        cleaned.drop(index=cleaned.index[~valid_labels], inplace=True)
        labels = labels.loc[valid_labels]
    normalized_labels = labels.astype(str)
    if not cleaned[target_column].equals(normalized_labels):
        cleaned[target_column] = normalized_labels
    elif not copy:
        cleaned[target_column] = normalized_labels

    duplicate_rows_removed = 0
    if drop_duplicates:
        duplicate_rows_removed = int(cleaned.duplicated().sum())
        cleaned.drop_duplicates(inplace=True)

    cleaned.replace([np.inf, -np.inf], np.nan, inplace=True)

    if cleaned.empty:
        raise DatasetValidationError("No usable records remain after cleaning.")
    cleaned.reset_index(drop=True, inplace=True)

    report = {
        "original_rows": original_rows,
        "rows_with_missing_labels": rows_with_missing_labels,
        "duplicate_rows_removed": duplicate_rows_removed,
        "remaining_rows": len(cleaned),
        "missing_values_by_column": cleaned.isna().sum().to_dict(),
    }
    return cleaned, report


def load_cicids2017_dataset(
    data_dir: str | Path,
    target_column: str = CICIDS2017_LABEL_COLUMN,
    drop_duplicates: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Load compatible CICIDS2017 CSVs and combine them into one cleaned frame.

    The source CSVs remain untouched. Exact duplicate rows are removed from the
    combined in-memory dataset by default so copies cannot leak across splits.
    """
    directory = Path(data_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Dataset directory was not found: {directory}")
    if not directory.is_dir():
        raise DatasetValidationError(f"Dataset path is not a directory: {directory}")

    paths = sorted(directory.glob("*.csv"))
    if not paths:
        raise DatasetValidationError(f"No CSV dataset files were found in {directory}.")

    frames: list[pd.DataFrame] = []
    rows_by_file: dict[str, int] = {}
    class_counts_by_file: dict[str, dict[str, int]] = {}
    reference_columns: list[str] | None = None

    for path in paths:
        frame = load_csv(path)
        columns = frame.columns.tolist()
        if target_column not in columns:
            raise DatasetValidationError(
                f"Target column '{target_column}' is missing from {path.name}."
            )

        if reference_columns is None:
            reference_columns = columns
        elif set(columns) != set(reference_columns):
            missing = sorted(set(reference_columns) - set(columns))
            extra = sorted(set(columns) - set(reference_columns))
            raise DatasetValidationError(
                f"Incompatible feature schema in {path.name}; "
                f"missing columns: {missing}; additional columns: {extra}."
            )
        else:
            frame = frame.reindex(columns=reference_columns)

        rows_by_file[path.name] = len(frame)
        class_counts_by_file[path.name] = {
            str(label): int(count)
            for label, count in frame[target_column].value_counts(dropna=False).items()
        }

        # Narrow integer types when possible without changing any feature values.
        for column in frame.select_dtypes(include=["integer"]).columns:
            frame[column] = pd.to_numeric(frame[column], downcast="integer")
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True, copy=False)
    del frames

    cleaned, cleaning_report = clean_dataset(
        combined,
        target_column,
        drop_duplicates=drop_duplicates,
        copy=False,
    )
    class_counts = {
        str(label): int(count)
        for label, count in cleaned[target_column].value_counts().items()
    }

    report = {
        "files": [path.name for path in paths],
        "rows_by_file": rows_by_file,
        "class_counts_by_file": class_counts_by_file,
        "source_rows": sum(rows_by_file.values()),
        "combined_rows": len(cleaned),
        "columns": len(cleaned.columns),
        "target_column": target_column,
        "feature_columns": [column for column in cleaned.columns if column != target_column],
        "class_counts": class_counts,
        "cleaning": cleaning_report,
        "duplicate_policy": (
            "Exact duplicates removed across the combined dataset before splitting."
            if drop_duplicates
            else "Exact duplicates retained."
        ),
    }
    return cleaned, report
