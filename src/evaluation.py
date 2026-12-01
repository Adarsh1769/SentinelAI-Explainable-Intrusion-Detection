"""Evaluation metrics for trained traffic classifiers."""

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)


def evaluate_classifier(
    estimator: Any,
    X: Any,
    y_true: Sequence,
    labels: Sequence | None = None,
) -> dict:
    """Return metrics with explicit support for every requested class.

    Macro and weighted averages are calculated over classes represented in
    ``y_true``. Classes absent from the evaluation split are still reported with
    support zero, but are not treated as evaluated.
    """
    y_true_array = np.asarray(y_true)
    if y_true_array.size == 0:
        raise ValueError("Cannot evaluate a model with an empty target set.")

    y_pred = estimator.predict(X)
    estimator_classes = list(getattr(estimator, "classes_", np.unique(y_true_array)))
    all_labels = list(labels) if labels is not None else estimator_classes
    evaluated_labels = [label for label in all_labels if np.any(y_true_array == label)]
    if not evaluated_labels:
        raise ValueError("No requested class labels are present in the evaluation targets.")

    report = classification_report(
        y_true_array,
        y_pred,
        labels=evaluated_labels,
        output_dict=True,
        zero_division=0,
    )
    per_class = {}
    for label in all_labels:
        metrics = report.get(str(label))
        if metrics is None:
            per_class[str(label)] = {
                "precision": 0.0,
                "recall": 0.0,
                "f1_score": 0.0,
                "support": 0,
                "evaluated": False,
            }
        else:
            per_class[str(label)] = {
                "precision": float(metrics["precision"]),
                "recall": float(metrics["recall"]),
                "f1_score": float(metrics["f1-score"]),
                "support": int(metrics["support"]),
                "evaluated": True,
            }

    macro = report["macro avg"]
    weighted = report["weighted avg"]
    result = {
        "accuracy": float(accuracy_score(y_true_array, y_pred)),
        "precision_macro": float(macro["precision"]),
        "recall_macro": float(macro["recall"]),
        "f1_macro": float(macro["f1-score"]),
        "precision_weighted": float(weighted["precision"]),
        "recall_weighted": float(weighted["recall"]),
        "f1_weighted": float(weighted["f1-score"]),
        "support": int(y_true_array.size),
        "class_metrics": per_class,
        "confusion_matrix": confusion_matrix(
            y_true_array, y_pred, labels=all_labels
        ).tolist(),
        "confusion_matrix_labels": [str(label) for label in all_labels],
        "classification_report": report,
        "roc_auc": None,
        "roc_auc_note": None,
    }

    result["roc_auc"], result["roc_auc_note"] = _roc_auc(
        estimator, X, y_true_array, estimator_classes, all_labels
    )
    return result


def _roc_auc(
    estimator: Any,
    X: Any,
    y_true: np.ndarray,
    estimator_classes: list,
    all_labels: list,
) -> tuple[float | None, str | None]:
    if not hasattr(estimator, "predict_proba"):
        return None, "Estimator does not provide predict_proba."

    present_labels = list(dict.fromkeys(y_true.tolist()))
    if len(present_labels) < 2:
        return None, "ROC-AUC requires at least two classes in the evaluation split."
    missing_labels = [label for label in all_labels if label not in present_labels]
    if missing_labels:
        return None, (
            "ROC-AUC is undefined because these trained classes have no evaluation "
            f"records: {', '.join(map(str, missing_labels))}."
        )

    probabilities = estimator.predict_proba(X)
    try:
        if len(estimator_classes) == 2:
            positive_label = estimator_classes[1]
            binary_targets = (y_true == positive_label).astype(int)
            score = roc_auc_score(binary_targets, probabilities[:, 1])
        else:
            score = roc_auc_score(
                y_true,
                probabilities,
                labels=estimator_classes,
                multi_class="ovr",
                average="macro",
            )
    except ValueError as exc:
        return None, f"ROC-AUC could not be calculated: {exc}"
    return float(score), None
