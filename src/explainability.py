"""SHAP explanations for SentinelAI's saved tree-classifier pipeline.

SHAP values describe the model's output behavior for the selected class. They
do not establish feature causality or confirm that a security incident occurred.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from config.config import CICIDS2017_LABEL_COLUMN
from src.prediction import (
    DEFAULT_MODEL_PATH,
    PredictionError,
    _as_frame,
    _prepare_features,
    expected_features,
    load_model,
    validate_model,
)

DEFAULT_MAX_ROWS = 5
DEFAULT_TOP_FEATURES = 10


class ExplanationError(ValueError):
    """Raised when a prediction cannot be explained reliably."""


class ShapExplainer:
    """Reusable SHAP TreeExplainer bound to one fitted SentinelAI pipeline."""

    def __init__(
        self,
        model: Pipeline | None = None,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        max_rows: int = DEFAULT_MAX_ROWS,
        top_features: int = DEFAULT_TOP_FEATURES,
    ) -> None:
        if max_rows < 1:
            raise ExplanationError("max_rows must be at least 1.")
        if top_features < 1:
            raise ExplanationError("top_features must be at least 1.")

        self.model = validate_model(model) if model is not None else load_model(model_path)
        classifier = self.model.named_steps["classifier"]
        if not hasattr(classifier, "estimators_"):
            raise ExplanationError(
                "SHAP TreeExplainer requires the saved tree-based classifier."
            )
        self.max_rows = max_rows
        self.top_features = min(top_features, len(expected_features(self.model)))
        self.feature_names = self._transformed_feature_names()
        try:
            self.explainer = shap.TreeExplainer(classifier)
        except Exception as exc:
            raise ExplanationError(f"Unable to initialize SHAP TreeExplainer: {exc}") from exc

    def _transformed_feature_names(self) -> list[str]:
        preprocessor = self.model.named_steps["preprocessor"]
        try:
            raw_names = preprocessor.get_feature_names_out()
        except Exception as exc:
            raise ExplanationError(
                f"Unable to get names for preprocessed model features: {exc}"
            ) from exc

        names = [str(name).split("__", 1)[-1] for name in raw_names]
        if len(names) != len(set(names)):
            raise ExplanationError(
                "Preprocessing produced ambiguous duplicate feature names; "
                "cannot safely map SHAP values to source features."
            )
        return names

    def explain_record(
        self,
        record: Mapping[str, Any] | pd.Series | pd.DataFrame,
        top_features: int | None = None,
        target_column: str = CICIDS2017_LABEL_COLUMN,
    ) -> dict:
        """Explain one record for its predicted class."""
        frame = _as_frame(record)
        explanations = self.explain_records(
            frame,
            top_features=top_features,
            target_column=target_column,
        )
        return explanations[0]

    def explain_records(
        self,
        records: pd.DataFrame,
        top_features: int | None = None,
        target_column: str = CICIDS2017_LABEL_COLUMN,
    ) -> list[dict]:
        """Explain a bounded batch of records for each row's predicted class."""
        if records.empty:
            raise ExplanationError("Explanation input contains no records.")
        if len(records) > self.max_rows:
            raise ExplanationError(
                f"Explanation batch has {len(records)} rows; the configured limit "
                f"is {self.max_rows}. Explain a smaller batch."
            )
        count = self.top_features if top_features is None else top_features
        if count < 1:
            raise ExplanationError("top_features must be at least 1.")
        count = min(count, len(self.feature_names))

        try:
            features, _, _ = _prepare_features(
                records,
                self.model,
                target_column=target_column,
            )
        except PredictionError as exc:
            raise ExplanationError(str(exc)) from exc
        preprocessor = self.model.named_steps["preprocessor"]
        classifier = self.model.named_steps["classifier"]

        try:
            transformed = np.asarray(preprocessor.transform(features), dtype=float)
            predictions = self.model.predict(features)
            probabilities = self.model.predict_proba(features)
            shap_output = self.explainer.shap_values(
                transformed,
                check_additivity=False,
            )
        except PredictionError as exc:
            raise ExplanationError(str(exc)) from exc
        except Exception as exc:
            raise ExplanationError(f"SHAP prediction explanation failed: {exc}") from exc

        if transformed.ndim != 2 or transformed.shape[1] != len(self.feature_names):
            raise ExplanationError(
                "Transformed input shape does not match the SHAP feature names."
            )
        if not np.isfinite(transformed).all():
            raise ExplanationError("Preprocessed feature data contains non-finite values.")

        values_by_class = _normalize_shap_values(
            shap_output,
            sample_count=len(features),
            feature_count=len(self.feature_names),
            class_count=len(classifier.classes_),
        )
        base_values = _normalize_base_values(
            self.explainer.expected_value,
            sample_count=len(features),
            class_count=len(classifier.classes_),
        )
        if not np.isfinite(values_by_class).all() or not np.isfinite(base_values).all():
            raise ExplanationError("SHAP returned non-finite explanation values.")

        results = []
        for row_index, predicted_class in enumerate(predictions):
            class_index = list(classifier.classes_).index(predicted_class)
            contributions = values_by_class[row_index, :, class_index]
            ranked_indices = np.argsort(np.abs(contributions))[::-1][:count]
            feature_rows = []
            for rank, feature_index in enumerate(ranked_indices, start=1):
                contribution = float(contributions[feature_index])
                direction = (
                    "toward" if contribution > 0 else
                    "away" if contribution < 0 else
                    "neutral"
                )
                feature_name = self.feature_names[feature_index]
                feature_rows.append(
                    {
                        "rank": rank,
                        "feature": feature_name,
                        "value": _json_safe(features.iloc[row_index][feature_name]),
                        "shap_value": contribution,
                        "direction": direction,
                    }
                )

            confidence = float(probabilities[row_index, class_index])
            base_value = float(base_values[row_index, class_index])
            predicted_probability = confidence
            shap_sum = base_value + float(contributions.sum())
            results.append(
                {
                    "predicted_class": str(predicted_class),
                    "status": (
                        "benign"
                        if str(predicted_class).casefold() == "benign"
                        else "malicious"
                    ),
                    "confidence": confidence,
                    "confidence_note": (
                        "Uncalibrated predicted-class model probability; not a "
                        "real-world attack probability."
                    ),
                    "explained_output": (
                        "Random Forest predicted-class probability output "
                        "(TreeExplainer output)"
                    ),
                    "base_value": base_value,
                    "predicted_class_probability": predicted_probability,
                    "shap_additive_output": shap_sum,
                    "additivity_difference_from_probability": (
                        shap_sum - predicted_probability
                    ),
                    "top_features": feature_rows,
                    "positive_contributions": [
                        row for row in feature_rows if row["shap_value"] > 0
                    ],
                    "negative_contributions": [
                        row for row in feature_rows if row["shap_value"] < 0
                    ],
                    "feature_importance_ranking": feature_rows.copy(),
                    "chart_data": {
                        "features": [row["feature"] for row in feature_rows],
                        "shap_values": [row["shap_value"] for row in feature_rows],
                        "positive": [
                            row["shap_value"] if row["shap_value"] > 0 else 0.0
                            for row in feature_rows
                        ],
                        "negative": [
                            row["shap_value"] if row["shap_value"] < 0 else 0.0
                            for row in feature_rows
                        ],
                    },
                    "summary": _summarize_contributions(
                        str(predicted_class),
                        feature_rows,
                    ),
                    "explanation_limit": {
                        "rows": self.max_rows,
                        "features": count,
                    },
                    "interpretation_note": (
                        "SHAP values explain how this model's input features "
                        "influenced its output; they do not prove causation or "
                        "confirm a security incident."
                    ),
                }
            )
        return results


def explain_record(
    record: Mapping[str, Any] | pd.Series | pd.DataFrame,
    model: Pipeline | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    top_features: int = DEFAULT_TOP_FEATURES,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> dict:
    """Convenience function to explain a single record with the saved model."""
    engine = ShapExplainer(
        model=model,
        model_path=model_path,
        max_rows=max_rows,
        top_features=top_features,
    )
    return engine.explain_record(record)


def explain_records(
    records: pd.DataFrame,
    model: Pipeline | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    top_features: int = DEFAULT_TOP_FEATURES,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> list[dict]:
    """Convenience function for a small bounded batch."""
    engine = ShapExplainer(
        model=model,
        model_path=model_path,
        max_rows=max_rows,
        top_features=top_features,
    )
    return engine.explain_records(records)


def _normalize_shap_values(
    values: Any,
    sample_count: int,
    feature_count: int,
    class_count: int,
) -> np.ndarray:
    """Normalize SHAP's list and ndarray output forms to (rows, features, classes)."""
    if isinstance(values, list):
        if len(values) != class_count:
            raise ExplanationError(
                f"SHAP returned {len(values)} class arrays for {class_count} model classes."
            )
        class_arrays = []
        for class_values in values:
            array = np.asarray(class_values, dtype=float)
            if array.ndim == 1 and sample_count == 1:
                array = array.reshape(1, -1)
            if array.shape != (sample_count, feature_count):
                raise ExplanationError(
                    f"Unexpected per-class SHAP shape {array.shape}; expected "
                    f"({sample_count}, {feature_count})."
                )
            class_arrays.append(array)
        return np.stack(class_arrays, axis=2)

    array = np.asarray(values, dtype=float)
    if array.ndim == 2 and class_count == 1:
        array = array[:, :, np.newaxis]
    elif array.ndim == 2 and class_count == 2 and array.shape == (
        sample_count,
        feature_count,
    ):
        # Some explainers return only the positive-class values for binary output.
        array = np.stack([-array, array], axis=2)
    elif array.ndim == 3:
        if array.shape == (sample_count, feature_count, class_count):
            pass
        elif array.shape == (class_count, sample_count, feature_count):
            array = np.moveaxis(array, 0, 2)
        elif array.shape == (sample_count, class_count, feature_count):
            array = np.moveaxis(array, 1, 2)
        else:
            raise ExplanationError(
                f"Unexpected SHAP array shape {array.shape}; expected "
                f"({sample_count}, {feature_count}, {class_count})."
            )
    else:
        raise ExplanationError(
            f"Unexpected SHAP output dimensions: {array.shape}."
        )

    if array.shape != (sample_count, feature_count, class_count):
        raise ExplanationError(
            f"Normalized SHAP shape {array.shape} does not match "
            f"({sample_count}, {feature_count}, {class_count})."
        )
    return array


def _normalize_base_values(
    values: Any,
    sample_count: int,
    class_count: int,
) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim == 0:
        array = np.full((sample_count, class_count), float(array))
    elif array.ndim == 1:
        if array.shape[0] == class_count:
            array = np.tile(array, (sample_count, 1))
        elif class_count == 1 and array.shape[0] == sample_count:
            array = array.reshape(sample_count, 1)
    elif array.ndim == 2:
        if array.shape == (sample_count, class_count):
            pass
        elif array.shape == (class_count, sample_count):
            array = array.T
    elif array.ndim == 3 and array.shape[0] == sample_count:
        array = array[:, 0, :]

    if array.shape != (sample_count, class_count):
        raise ExplanationError(
            f"Unexpected SHAP base value shape {array.shape}; expected "
            f"({sample_count}, {class_count})."
        )
    return array


def _summarize_contributions(predicted_class: str, features: list[dict]) -> str:
    if not features:
        return f"No feature contributions were available for {predicted_class}."
    strongest = features[0]
    direction_text = {
        "toward": "pushed the model output toward",
        "away": "pushed the model output away from",
        "neutral": "had no directional contribution to",
    }[strongest["direction"]]
    text = (
        f"{strongest['feature']} had the largest displayed contribution and "
        f"{direction_text} the predicted class {predicted_class} "
        f"(SHAP value {strongest['shap_value']:.6g})."
    )
    if len(features) > 1:
        remaining = features[1:]
        toward = sum(row["shap_value"] > 0 for row in remaining)
        away = sum(row["shap_value"] < 0 for row in remaining)
        text += (
            f" Among the other displayed features, {toward} contributed toward "
            f"and {away} away from that class."
        )
    return text


def _json_safe(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value
