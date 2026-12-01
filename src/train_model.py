"""Train and compare classifiers using the real CICIDS2017 CSV dataset."""

import argparse
import gc
import json
import math
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.exceptions import ConvergenceWarning

from config.config import (
    ARTIFACTS_DIR,
    CICIDS2017_LABEL_COLUMN,
    MODELS_DIR,
    RANDOM_SEED,
    RAW_DATA_DIR,
    TEST_SIZE,
)
from src.data_loader import DatasetValidationError, load_cicids2017_dataset
from src.evaluation import evaluate_classifier
from src.preprocessing import build_preprocessor, split_dataset

DEFAULT_MAX_ROWS = 200_000
RARE_CLASS_KEEP_ALL_THRESHOLD = 1_000


def stratified_cap(
    frame: pd.DataFrame,
    target_column: str,
    max_rows: int,
    rare_class_keep_all_threshold: int = RARE_CLASS_KEEP_ALL_THRESHOLD,
) -> tuple[pd.DataFrame, dict]:
    """Create a deterministic, label-preserving sample under a row limit.

    All records from classes at or below the rare-class threshold are retained.
    Remaining capacity is apportioned proportionally across other classes.
    No synthetic or repeated records are created.
    """
    if max_rows <= 0 or len(frame) <= max_rows:
        return frame, {
            "applied": False,
            "max_rows": max_rows,
            "selected_rows": len(frame),
            "rare_classes_kept_in_full": [],
        }

    counts = frame[target_column].value_counts()
    if len(counts) > max_rows:
        raise DatasetValidationError(
            f"max_rows={max_rows} is smaller than the {len(counts)} classes; "
            "increase the cap so every class can be represented."
        )

    rare_labels = counts[counts <= rare_class_keep_all_threshold].index.tolist()
    reserved_rows = int(counts.loc[rare_labels].sum()) if rare_labels else 0
    common_counts = counts.drop(index=rare_labels)
    remaining_budget = max_rows - reserved_rows

    if remaining_budget < 0:
        raise DatasetValidationError(
            "The row cap is smaller than the number of records reserved for rare "
            "classes. Increase --max-rows to preserve all rare-class records."
        )
    if common_counts.empty:
        selected_counts = counts.to_dict()
    else:
        if remaining_budget < len(common_counts):
            raise DatasetValidationError(
                "The row cap cannot include every class after preserving all "
                "records from the rare classes. Increase --max-rows."
            )
        allocations = _proportional_allocations(common_counts, remaining_budget)
        selected_counts = {label: int(count) for label, count in allocations.items()}
        selected_counts.update({label: int(counts[label]) for label in rare_labels})

    sampled_parts = []
    for index, (label, sample_count) in enumerate(selected_counts.items()):
        group = frame.loc[frame[target_column] == label]
        sampled_parts.append(
            group.sample(
                n=min(int(sample_count), len(group)),
                random_state=RANDOM_SEED + index,
            )
        )

    sampled = (
        pd.concat(sampled_parts, ignore_index=True)
        .sample(frac=1, random_state=RANDOM_SEED)
        .reset_index(drop=True)
    )
    return sampled, {
        "applied": True,
        "max_rows": max_rows,
        "selected_rows": len(sampled),
        "rare_class_keep_all_threshold": rare_class_keep_all_threshold,
        "rare_classes_kept_in_full": {
            str(label): int(counts[label]) for label in rare_labels
        },
        "selected_class_counts": {
            str(label): int(count)
            for label, count in sampled[target_column].value_counts().items()
        },
    }


def _proportional_allocations(counts: pd.Series, budget: int) -> dict:
    """Allocate at least one row per class, then apportion by largest remainder."""
    labels = counts.index.tolist()
    capacities = counts.astype(int).to_dict()
    allocations = {label: 1 for label in labels}
    remaining = budget - len(labels)

    while remaining > 0:
        available_labels = [
            label for label in labels if allocations[label] < capacities[label]
        ]
        if not available_labels:
            break
        available_total = sum(capacities[label] - allocations[label] for label in available_labels)
        exact = {
            label: remaining
            * (capacities[label] - allocations[label])
            / available_total
            for label in available_labels
        }
        additions = {
            label: min(
                capacities[label] - allocations[label],
                math.floor(exact[label]),
            )
            for label in available_labels
        }
        added = sum(additions.values())
        for label, amount in additions.items():
            allocations[label] += amount
        remaining -= added
        if remaining == 0:
            break

        ranked = sorted(
            available_labels,
            key=lambda label: exact[label] - math.floor(exact[label]),
            reverse=True,
        )
        for label in ranked:
            if remaining == 0:
                break
            if allocations[label] < capacities[label]:
                allocations[label] += 1
                remaining -= 1

    return allocations


def _make_model_pipelines(
    X_train: pd.DataFrame,
    random_forest_estimators: int,
    random_forest_max_depth: int | None,
    logistic_max_iter: int,
    n_jobs: int,
) -> dict[str, Pipeline]:
    preprocessor = build_preprocessor(X_train)
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=random_forest_estimators,
            max_depth=random_forest_max_depth,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=n_jobs,
        ),
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=logistic_max_iter,
            random_state=RANDOM_SEED,
        ),
    }
    return {
        name: Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                ("classifier", estimator),
            ]
        )
        for name, estimator in models.items()
    }


def train_and_evaluate(args: argparse.Namespace) -> dict:
    """Load real records, compare models on validation data, test the winner."""
    dataset, dataset_report = load_cicids2017_dataset(
        args.data_dir,
        target_column=args.target_column,
        drop_duplicates=True,
    )
    original_rows = len(dataset)
    full_class_counts = dataset[args.target_column].value_counts().to_dict()
    print(f"Combined usable rows: {original_rows:,} across {len(dataset_report['files'])} files")
    print("Rows by file:")
    for filename, rows in dataset_report["rows_by_file"].items():
        print(f"  {filename}: {rows:,}")
    print(f"Exact duplicate rows removed: {dataset_report['cleaning']['duplicate_rows_removed']:,}")
    print("Class support after cleaning:")
    for label, support in full_class_counts.items():
        print(f"  {label}: {support:,}")

    selected, sample_report = stratified_cap(
        dataset,
        args.target_column,
        args.max_rows,
    )
    del dataset
    gc.collect()

    outer_split = split_dataset(
        selected,
        args.target_column,
        test_size=args.test_size,
        drop_duplicates=False,
    )
    del selected
    gc.collect()

    train_for_validation = outer_split.X_train.copy()
    train_for_validation[args.target_column] = outer_split.y_train
    validation_split = split_dataset(
        train_for_validation,
        args.target_column,
        test_size=args.validation_size,
        drop_duplicates=False,
    )
    del train_for_validation
    gc.collect()

    pipelines = _make_model_pipelines(
        validation_split.X_train,
        random_forest_estimators=args.rf_estimators,
        random_forest_max_depth=args.rf_max_depth,
        logistic_max_iter=args.logistic_max_iter,
        n_jobs=args.n_jobs,
    )

    validation_results = {}
    model_diagnostics = {}
    for model_name, pipeline in pipelines.items():
        print(
            f"Fitting {model_name} on {len(validation_split.X_train):,} training "
            f"records; validating on {len(validation_split.X_test):,} records..."
        )
        with warnings.catch_warnings(record=True) as fit_warnings:
            warnings.simplefilter("always", ConvergenceWarning)
            pipeline.fit(validation_split.X_train, validation_split.y_train)
        convergence_messages = [
            str(warning.message)
            for warning in fit_warnings
            if issubclass(warning.category, ConvergenceWarning)
        ]
        fitted_classifier = pipeline.named_steps["classifier"]
        model_diagnostics[model_name] = {
            "converged": not convergence_messages,
            "convergence_warnings": convergence_messages,
            "iterations": (
                np.asarray(fitted_classifier.n_iter_).astype(int).tolist()
                if hasattr(fitted_classifier, "n_iter_")
                else None
            ),
        }
        if convergence_messages:
            print(f"  WARNING: {model_name} did not converge: {convergence_messages[0]}")
        validation_results[model_name] = evaluate_classifier(
            pipeline,
            validation_split.X_test,
            validation_split.y_test,
            labels=list(pipeline.named_steps["classifier"].classes_),
        )
        metrics = validation_results[model_name]
        print(
            f"  validation macro-F1={metrics['f1_macro']:.4f}, "
            f"weighted-F1={metrics['f1_weighted']:.4f}, "
            f"accuracy={metrics['accuracy']:.4f}"
        )

    selected_name = max(
        validation_results,
        key=lambda name: (
            validation_results[name]["f1_macro"],
            validation_results[name]["f1_weighted"],
        ),
    )
    best_model = pipelines[selected_name]
    test_classes = list(best_model.named_steps["classifier"].classes_)
    test_metrics = evaluate_classifier(
        best_model,
        outer_split.X_test,
        outer_split.y_test,
        labels=test_classes,
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "sentinelai_best_model.joblib"
    results_path = ARTIFACTS_DIR / "training_results.json"
    joblib.dump(best_model, model_path, compress=3)

    reloaded_model = joblib.load(model_path)
    sample_prediction = best_model.predict(outer_split.X_test.iloc[:1])
    reloaded_prediction = reloaded_model.predict(outer_split.X_test.iloc[:1])
    if not np.array_equal(sample_prediction, reloaded_prediction):
        raise RuntimeError("The saved model did not reproduce its pre-save prediction.")

    result = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_report,
        "full_class_counts_after_cleaning": {
            str(label): int(count) for label, count in full_class_counts.items()
        },
        "sample": sample_report,
        "split": {
            "random_seed": RANDOM_SEED,
            "test_size": args.test_size,
            "validation_size_of_training_pool": args.validation_size,
            "training_rows": len(validation_split.X_train),
            "validation_rows": len(validation_split.X_test),
            "final_test_rows": len(outer_split.X_test),
            "final_test_class_support": {
                str(label): int(count)
                for label, count in outer_split.y_test.value_counts().items()
            },
            "training_only_classes": outer_split.training_only_classes,
            "trained_classes_missing_from_test": [
                str(label)
                for label in test_classes
                if label not in set(outer_split.y_test)
            ],
        },
        "class_imbalance": {
            "handling": "class_weight='balanced' for both classifiers",
            "selection_metric": "validation macro F1; weighted F1 breaks ties",
            "interpretation": (
                "Rare classes are preserved. Classes absent from a holdout split "
                "have support zero and are not independently evaluated there."
            ),
        },
        "validation_results": validation_results,
        "model_diagnostics": model_diagnostics,
        "selected_model": selected_name,
        "selection_basis": "Validation macro F1, with validation weighted F1 as tie-breaker.",
        "final_test_results": test_metrics,
        "saved_model_path": str(model_path),
        "saved_model_reload_prediction_verified": True,
        "saved_results_path": str(results_path),
    }
    with results_path.open("w", encoding="utf-8") as result_file:
        json.dump(result, result_file, indent=2, ensure_ascii=False)

    print(f"Selected model (validation only): {selected_name}")
    print(
        f"Final holdout test: accuracy={test_metrics['accuracy']:.4f}, "
        f"macro-F1={test_metrics['f1_macro']:.4f}, "
        f"weighted-F1={test_metrics['f1_weighted']:.4f}, "
        f"ROC-AUC={test_metrics['roc_auc']}"
    )
    print(f"Saved model: {model_path}")
    print(f"Saved results: {results_path}")
    return result


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate SentinelAI models on CICIDS2017 CSV files."
    )
    parser.add_argument("--data-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--target-column", default=CICIDS2017_LABEL_COLUMN)
    parser.add_argument(
        "--max-rows",
        type=int,
        default=DEFAULT_MAX_ROWS,
        help=(
            "Maximum real records after combining and deduplication. The default "
            "200000 limits memory use; use 0 to train on all records."
        ),
    )
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    parser.add_argument("--validation-size", type=float, default=0.20)
    parser.add_argument("--rf-estimators", type=int, default=100)
    parser.add_argument("--rf-max-depth", type=int, default=20)
    parser.add_argument("--logistic-max-iter", type=int, default=1000)
    parser.add_argument("--n-jobs", type=int, default=1)
    return parser


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(errors="backslashreplace")
    args = build_argument_parser().parse_args()
    if args.max_rows < 0:
        raise SystemExit("--max-rows must be 0 (unlimited) or a positive integer.")
    if args.rf_estimators < 1:
        raise SystemExit("--rf-estimators must be at least 1.")
    if args.logistic_max_iter < 1:
        raise SystemExit("--logistic-max-iter must be at least 1.")
    try:
        train_and_evaluate(args)
    except (DatasetValidationError, FileNotFoundError, ValueError, OSError) as exc:
        raise SystemExit(f"Training failed: {exc}") from exc


if __name__ == "__main__":
    main()
