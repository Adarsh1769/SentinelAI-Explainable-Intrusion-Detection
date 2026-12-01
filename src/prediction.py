"""Single-record and batch inference using the saved SentinelAI pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Iterator, Mapping

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from config.config import CICIDS2017_LABEL_COLUMN, MODELS_DIR
from src.threat_scoring import SeverityConfig, score_threat

DEFAULT_MODEL_PATH = MODELS_DIR / "sentinelai_best_model.joblib"
OUTPUT_COLUMNS = {
    "predicted_class": "sentinelai_predicted_class",
    "status": "sentinelai_status",
    "confidence": "sentinelai_confidence",
    "severity": "sentinelai_severity",
    "severity_score": "sentinelai_severity_score",
    "timestamp": "sentinelai_timestamp_utc",
    "error": "sentinelai_error",
}


class PredictionError(ValueError):
    """Raised when an input record or saved model cannot be used for prediction."""


@dataclass
class BatchPredictionResult:
    """Batch results and counters; each input row remains in its original order."""

    frame: pd.DataFrame
    processed_records: int
    successful_predictions: int
    prediction_failures: int
    ignored_columns: list[str]


def load_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> Pipeline:
    """Load and validate the fitted Joblib pipeline."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Trained model was not found: {path}")
    if not path.is_file():
        raise PredictionError(f"Model path is not a file: {path}")
    try:
        model = joblib.load(path)
    except (OSError, EOFError, ValueError, ImportError, AttributeError) as exc:
        raise PredictionError(f"Unable to load the trained model at {path}: {exc}") from exc
    return validate_model(model)


def validate_model(model: Any) -> Pipeline:
    """Confirm the object is the expected fitted preprocessing/classifier pipeline."""
    if not isinstance(model, Pipeline):
        raise PredictionError("The saved model must be a fitted scikit-learn Pipeline.")
    if "preprocessor" not in model.named_steps or "classifier" not in model.named_steps:
        raise PredictionError(
            "The model pipeline must contain 'preprocessor' and 'classifier' steps."
        )
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    if not hasattr(preprocessor, "feature_names_in_"):
        raise PredictionError("The model preprocessor has not been fitted with named features.")
    if not hasattr(classifier, "classes_"):
        raise PredictionError("The model classifier has not been fitted.")
    if len(preprocessor.feature_names_in_) == 0:
        raise PredictionError("The model contains no expected input features.")
    return model


def expected_features(model: Pipeline) -> list[str]:
    """Return original model input names in the exact fitted order."""
    return [str(name) for name in model.named_steps["preprocessor"].feature_names_in_]


def _as_frame(record: Mapping[str, Any] | pd.Series | pd.DataFrame) -> pd.DataFrame:
    if isinstance(record, pd.DataFrame):
        if len(record) != 1:
            raise PredictionError("A single-record prediction requires exactly one row.")
        frame = record.copy()
    elif isinstance(record, pd.Series):
        frame = record.to_frame().T
    elif isinstance(record, Mapping):
        frame = pd.DataFrame([dict(record)])
    else:
        raise PredictionError("Prediction input must be a mapping, Series, or one-row DataFrame.")
    if frame.columns.duplicated().any():
        duplicated = frame.columns[frame.columns.duplicated()].astype(str).tolist()
        raise PredictionError(f"Input has duplicate column names: {', '.join(duplicated)}")
    return frame


def _prepare_features(
    frame: pd.DataFrame,
    model: Pipeline,
    target_column: str = CICIDS2017_LABEL_COLUMN,
    allow_invalid_numeric: bool = False,
) -> tuple[pd.DataFrame, list[str], dict[int, str]]:
    frame = frame.copy()
    frame.columns = [
        str(column).strip().lstrip("\ufeff") for column in frame.columns
    ]
    if frame.columns.duplicated().any():
        duplicates = frame.columns[frame.columns.duplicated()].astype(str).tolist()
        raise PredictionError(
            f"Input has duplicate column names after whitespace normalization: "
            f"{', '.join(duplicates)}"
        )
    required = expected_features(model)
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise PredictionError(
            f"Missing {len(missing)} required model feature(s): {', '.join(missing)}"
        )

    ignored_columns = [
        str(column)
        for column in frame.columns
        if column not in required
    ]
    # Select only the saved model's original columns, restoring training order.
    features = frame.loc[:, required].copy()
    invalid_rows: dict[int, str] = {}

    numeric_columns: list[str] = []
    for name, _, columns in model.named_steps["preprocessor"].transformers_:
        if name == "numeric":
            numeric_columns.extend(str(column) for column in columns)

    for column in numeric_columns:
        raw = features[column]
        converted = pd.to_numeric(raw, errors="coerce")
        invalid = raw.notna() & converted.isna()
        if invalid.any():
            for position in np.flatnonzero(invalid.to_numpy()):
                invalid_rows[position] = (
                    f"Feature '{column}' contains a non-numeric value; "
                    "provide a number or a missing value."
                )
            if not allow_invalid_numeric:
                row_positions = (np.flatnonzero(invalid.to_numpy())[:5] + 1).tolist()
                raise PredictionError(
                    f"Feature '{column}' contains non-numeric values at input row(s) "
                    f"{row_positions}; provide numeric values or missing values."
                )
        features[column] = converted.replace([np.inf, -np.inf], np.nan)

    if features.columns.tolist() != required:
        raise PredictionError("Input features could not be aligned to the trained feature order.")
    return features, ignored_columns, invalid_rows


def _predict_prepared(
    features: pd.DataFrame,
    model: Pipeline,
    severity_config: SeverityConfig | None = None,
) -> list[dict]:
    try:
        predictions = model.predict(features)
        probabilities = model.predict_proba(features) if hasattr(model, "predict_proba") else None
    except Exception as exc:
        raise PredictionError(f"Model prediction failed: {exc}") from exc

    classes = list(model.named_steps["classifier"].classes_)
    results: list[dict] = []
    for position, predicted_class in enumerate(predictions):
        confidence = None
        probability_map = None
        if probabilities is not None:
            probability_map = {
                str(label): float(probabilities[position, index])
                for index, label in enumerate(classes)
            }
            predicted_index = classes.index(predicted_class)
            confidence = float(probabilities[position, predicted_index])

        severity = score_threat(
            str(predicted_class),
            confidence,
            config=severity_config,
        )
        results.append(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "predicted_class": str(predicted_class),
                "status": "benign" if not severity["is_malicious"] else "malicious",
                "confidence": confidence,
                "confidence_note": (
                    "Model score only; not a calibrated real-world attack probability."
                    if confidence is not None
                    else "This model does not expose class probabilities."
                ),
                "probabilities": probability_map,
                "severity": severity["severity"],
                "severity_score": severity["score"],
                "severity_rule": severity["rule"],
                "is_confirmed_incident": False,
            }
        )
    return results


def predict_record(
    record: Mapping[str, Any] | pd.Series | pd.DataFrame,
    model: Pipeline | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    severity_config: SeverityConfig | None = None,
) -> dict:
    """Predict one traffic record and return a database-ready history structure."""
    active_model = validate_model(model) if model is not None else load_model(model_path)
    frame = _as_frame(record)
    features, ignored_columns, _ = _prepare_features(frame, active_model)
    result = _predict_prepared(features, active_model, severity_config)[0]
    result["input_features"] = _json_safe_record(features.iloc[0].to_dict())
    result["ignored_columns"] = ignored_columns
    result["prediction_error"] = None
    return result


def predict_batch(
    records: pd.DataFrame,
    model: Pipeline | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    batch_size: int = 5_000,
    severity_config: SeverityConfig | None = None,
) -> BatchPredictionResult:
    """Predict a DataFrame in bounded batches while preserving every input row.

    Invalid rows are retained and receive a row-level error instead of being
    silently dropped. Missing required columns are a dataset-level error.
    """
    if records.empty:
        raise PredictionError("Prediction input contains no records.")
    if batch_size < 1:
        raise PredictionError("batch_size must be at least 1.")
    active_model = validate_model(model) if model is not None else load_model(model_path)
    features, ignored_columns, invalid_rows = _prepare_features(
        records,
        active_model,
        allow_invalid_numeric=True,
    )

    enriched = records.copy()
    for column in OUTPUT_COLUMNS.values():
        if column in enriched.columns:
            raise PredictionError(
                f"Input already contains reserved output column '{column}'."
            )

    predictions: list[dict | None] = [None] * len(features)
    failures: dict[int, str] = dict(invalid_rows)
    for start in range(0, len(features), batch_size):
        stop = min(start + batch_size, len(features))
        valid_positions = [
            position for position in range(start, stop) if position not in failures
        ]
        if not valid_positions:
            continue
        batch = features.iloc[valid_positions]
        try:
            batch_results = _predict_prepared(batch, active_model, severity_config)
            for position, result in zip(valid_positions, batch_results):
                predictions[position] = result
        except PredictionError:
            # Isolate the failing record, but allow other rows in this batch through.
            for position in valid_positions:
                try:
                    predictions[position] = _predict_prepared(
                        features.iloc[[position]], active_model, severity_config
                    )[0]
                except PredictionError as exc:
                    failures[position] = str(exc)

    for position, result in enumerate(predictions):
        if result is None:
            result = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "predicted_class": None,
                "status": "error",
                "confidence": None,
                "confidence_note": None,
                "probabilities": None,
                "severity": None,
                "severity_score": None,
                "severity_rule": None,
                "is_confirmed_incident": False,
            }
            predictions[position] = result
        result["input_features"] = _json_safe_record(features.iloc[position].to_dict())
        result["ignored_columns"] = ignored_columns
        result["prediction_error"] = failures.get(position)

    for output_key, output_column in OUTPUT_COLUMNS.items():
        if output_key == "error":
            enriched[output_column] = [item["prediction_error"] for item in predictions]
        else:
            enriched[output_column] = [item[output_key] for item in predictions]
    enriched["sentinelai_probabilities"] = [
        (
            None
            if item["probabilities"] is None
            else json.dumps(item["probabilities"], ensure_ascii=False)
        )
        for item in predictions
    ]

    successful = len(predictions) - len(failures)
    return BatchPredictionResult(
        frame=enriched,
        processed_records=len(enriched),
        successful_predictions=successful,
        prediction_failures=len(failures),
        ignored_columns=ignored_columns,
    )


def iter_predict_csv(
    csv_path: str | Path,
    model: Pipeline | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    chunksize: int = 5_000,
    severity_config: SeverityConfig | None = None,
) -> Iterator[BatchPredictionResult]:
    """Yield predictions for CSV chunks for low-memory/streaming consumers."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Prediction CSV was not found: {path}")
    if not path.is_file() or path.suffix.lower() != ".csv":
        raise PredictionError("Prediction input must be a .csv file.")
    if chunksize < 1:
        raise PredictionError("chunksize must be at least 1.")
    active_model = validate_model(model) if model is not None else load_model(model_path)

    try:
        header = pd.read_csv(path, nrows=0)
        _prepare_features(header, active_model)
        for chunk in pd.read_csv(path, chunksize=chunksize):
            yield predict_batch(
                chunk,
                model=active_model,
                batch_size=chunksize,
                severity_config=severity_config,
            )
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, OSError) as exc:
        raise PredictionError(f"Unable to read prediction CSV: {exc}") from exc


def predict_csv(
    csv_path: str | Path,
    model: Pipeline | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    chunksize: int = 5_000,
    severity_config: SeverityConfig | None = None,
) -> BatchPredictionResult:
    """Read and predict a CSV in chunks, returning a downloadable result frame."""
    chunk_results = list(
        iter_predict_csv(
            csv_path,
            model=model,
            model_path=model_path,
            chunksize=chunksize,
            severity_config=severity_config,
        )
    )
    if not chunk_results:
        raise PredictionError("Prediction CSV contains no records.")
    output = pd.concat([result.frame for result in chunk_results], ignore_index=True)
    return BatchPredictionResult(
        frame=output,
        processed_records=sum(result.processed_records for result in chunk_results),
        successful_predictions=sum(
            result.successful_predictions for result in chunk_results
        ),
        prediction_failures=sum(result.prediction_failures for result in chunk_results),
        ignored_columns=chunk_results[0].ignored_columns,
    )


def _json_safe_record(record: dict) -> dict:
    safe: dict[str, Any] = {}
    for key, value in record.items():
        if pd.isna(value):
            safe[str(key)] = None
        elif isinstance(value, np.generic):
            safe[str(key)] = value.item()
        else:
            safe[str(key)] = value
    return safe
