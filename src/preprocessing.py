"""Training-safe data preprocessing utilities.

The target is separated before transformations, and the split is performed
before fitting the ColumnTransformer. This prevents test-data leakage.
"""

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

from config.config import RANDOM_SEED, TEST_SIZE
from src.data_loader import DatasetValidationError, clean_dataset, validate_target_column


@dataclass
class DatasetSplit:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    feature_columns: list[str]
    class_counts: dict[str, int]
    training_only_classes: list[str]
    cleaning_report: dict


@dataclass
class PreprocessedSplit(DatasetSplit):
    preprocessor: ColumnTransformer


def build_preprocessor(feature_frame: pd.DataFrame) -> ColumnTransformer:
    """Build numeric/categorical transformations from training feature columns."""
    if feature_frame.empty:
        raise DatasetValidationError("No feature rows are available for preprocessing.")

    numeric_columns = feature_frame.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = [
        column for column in feature_frame.columns if column not in numeric_columns
    ]

    transformers = []
    if numeric_columns:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_columns))

    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical_columns))

    if not transformers:
        raise DatasetValidationError("The dataset has no usable feature columns.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def split_and_preprocess(
    frame: pd.DataFrame,
    target_column: str,
    test_size: float = TEST_SIZE,
    drop_duplicates: bool = True,
) -> PreprocessedSplit:
    """Split first, then fit a preprocessing transformer only on training data."""
    split = split_dataset(
        frame,
        target_column,
        test_size=test_size,
        drop_duplicates=drop_duplicates,
    )
    preprocessor = build_preprocessor(split.X_train)
    preprocessor.fit(split.X_train)
    return PreprocessedSplit(
        X_train=split.X_train,
        X_test=split.X_test,
        y_train=split.y_train,
        y_test=split.y_test,
        feature_columns=split.feature_columns,
        class_counts=split.class_counts,
        training_only_classes=split.training_only_classes,
        cleaning_report=split.cleaning_report,
        preprocessor=preprocessor,
    )


def split_dataset(
    frame: pd.DataFrame,
    target_column: str,
    test_size: float = TEST_SIZE,
    drop_duplicates: bool = True,
) -> DatasetSplit:
    """Split records while keeping singleton classes in training only."""
    if not 0 < test_size < 1:
        raise DatasetValidationError("test_size must be greater than 0 and less than 1.")
    if target_column not in frame.columns:
        raise DatasetValidationError(
            f"Target column '{target_column}' was not found in the dataset."
        )

    target_column = validate_target_column(frame, target_column)
    cleaned, cleaning_report = clean_dataset(
        frame,
        target_column,
        drop_duplicates=drop_duplicates,
    )

    y = cleaned[target_column].copy()
    X = cleaned.drop(columns=[target_column]).copy()
    X = X.replace([np.inf, -np.inf], np.nan)

    if X.shape[1] == 0:
        raise DatasetValidationError("No feature columns remain after separating the target.")

    class_counts = y.value_counts()
    singleton_mask = y.map(class_counts).eq(1)
    training_only_classes = sorted(
        str(label) for label in class_counts[class_counts.eq(1)].index
    )
    singleton_X = X.loc[singleton_mask]
    singleton_y = y.loc[singleton_mask]
    eligible_X = X.loc[~singleton_mask]
    eligible_y = y.loc[~singleton_mask]

    if eligible_y.empty:
        raise DatasetValidationError(
            "No class has enough records for a train/test evaluation split. "
            "Singleton classes are retained for training, but cannot be independently evaluated."
        )

    number_of_evaluable_classes = int(eligible_y.nunique())
    test_count = max(math.ceil(len(eligible_y) * test_size), number_of_evaluable_classes)
    test_count = min(test_count, len(eligible_y) - number_of_evaluable_classes)
    if test_count < number_of_evaluable_classes:
        raise DatasetValidationError(
            "There are too few records to place every evaluable class in both train and test."
        )

    X_train_eligible, X_test, y_train_eligible, y_test = train_test_split(
        eligible_X,
        eligible_y,
        test_size=test_count,
        random_state=RANDOM_SEED,
        stratify=eligible_y,
    )

    X_train = pd.concat([X_train_eligible, singleton_X], axis=0).sort_index()
    y_train = pd.concat([y_train_eligible, singleton_y], axis=0).sort_index()

    return DatasetSplit(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_columns=X.columns.tolist(),
        class_counts={str(label): int(count) for label, count in class_counts.items()},
        training_only_classes=training_only_classes,
        cleaning_report=cleaning_report,
    )


def transform_for_prediction(preprocessor: ColumnTransformer, frame: pd.DataFrame) -> pd.DataFrame:
    """Apply an already-fitted training preprocessor to prediction records."""
    if not getattr(preprocessor, "fitted_", False) and not hasattr(preprocessor, "transformers_"):
        raise DatasetValidationError("The preprocessing pipeline has not been fitted.")
    transformed = preprocessor.transform(frame)
    return pd.DataFrame(transformed)
