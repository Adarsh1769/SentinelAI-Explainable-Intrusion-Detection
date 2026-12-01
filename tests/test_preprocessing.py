import pandas as pd
import pytest

from src.data_loader import (
    DatasetValidationError,
    clean_dataset,
    load_csv,
    load_cicids2017_dataset,
    validate_target_column,
)
from src.preprocessing import build_preprocessor, split_and_preprocess, split_dataset


def test_load_csv_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_csv(tmp_path / "missing.csv")


def test_load_csv_rejects_empty_file(tmp_path):
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(DatasetValidationError):
        load_csv(empty_csv)


def test_missing_target_column_is_rejected():
    frame = pd.DataFrame({"flow_bytes": [100, 200], "flow_packets": [1, 2]})
    with pytest.raises(DatasetValidationError, match="Target column"):
        validate_target_column(frame, "Label")


def test_duplicate_removal_and_infinity_cleaning():
    frame = pd.DataFrame(
        {
            "Label": ["BENIGN", "BENIGN", "BENIGN", "Attack", "Attack"],
            "bytes": [100, 100, float("inf"), 300, 300],
        }
    )
    cleaned, report = clean_dataset(frame, "Label")

    assert len(cleaned) == 3
    assert report["duplicate_rows_removed"] == 2
    assert cleaned["bytes"].isna().sum() == 1


def test_split_keeps_target_out_of_features():
    frame = pd.DataFrame(
        {
            "protocol": ["TCP", "UDP", "TCP", "UDP", "TCP", "UDP", "TCP", "UDP"],
            "bytes": [10, 20, 30, 40, 50, 60, 70, 80],
            "Label": ["BENIGN", "Attack", "BENIGN", "Attack", "BENIGN", "Attack", "BENIGN", "Attack"],
        }
    )

    result = split_and_preprocess(frame, "Label", test_size=0.25)

    assert "Label" not in result.feature_columns
    assert set(result.feature_columns) == {"protocol", "bytes"}
    assert len(result.X_train) == 6
    assert len(result.X_test) == 2


def test_preprocessor_handles_numeric_and_categorical_columns():
    frame = pd.DataFrame(
        {
            "protocol": ["TCP", "UDP", "TCP", "UDP"],
            "bytes": [10.0, float("inf"), 30.0, 40.0],
        }
    ).replace(float("inf"), float("nan"))
    preprocessor = build_preprocessor(frame)
    transformed = preprocessor.fit_transform(frame)

    assert transformed.shape[0] == len(frame)
    assert transformed.shape[1] >= 2


def test_missing_target_labels_are_removed_before_string_conversion():
    frame = pd.DataFrame(
        {
            "flow_bytes": [10, 20, 30, 40, 50],
            "Label": [None, "BENIGN", "BENIGN", "Attack", "Attack"],
        }
    )

    cleaned, report = clean_dataset(frame, "Label", drop_duplicates=False)

    assert len(cleaned) == 4
    assert report["rows_with_missing_labels"] == 1
    assert "nan" not in set(cleaned["Label"])
    assert cleaned["Label"].isna().sum() == 0


def test_labels_are_trimmed_without_rewriting_source_spellings():
    web_attack_label = "Web Attack \ufffd XSS"
    frame = pd.DataFrame(
        {
            "flow_bytes": [1, 2, 3, 4],
            "Label": [" BENIGN ", "BENIGN", f" {web_attack_label} ", "Attack "],
        }
    )

    cleaned, _ = clean_dataset(frame, "Label", drop_duplicates=False)

    assert cleaned["Label"].tolist() == ["BENIGN", "BENIGN", web_attack_label, "Attack"]
    assert web_attack_label in set(cleaned["Label"])


def test_singleton_class_is_kept_in_training_only():
    frame = pd.DataFrame(
        {
            "flow_bytes": list(range(9)),
            "Label": ["BENIGN"] * 4 + ["DDoS"] * 4 + ["RareAttack"],
        }
    )

    split = split_dataset(frame, "Label", test_size=0.25, drop_duplicates=False)

    assert "RareAttack" in split.training_only_classes
    assert "RareAttack" in set(split.y_train)
    assert "RareAttack" not in set(split.y_test)


def test_dataset_files_are_schema_checked_and_combined(tmp_path):
    first = pd.DataFrame(
        {
            "bytes": [1, 2, 3, 4],
            "Label": ["BENIGN", "BENIGN", "Attack", "Attack"],
        }
    )
    second = pd.DataFrame(
        {
            "Label": ["BENIGN", "Attack"],
            "bytes": [1, 5],
        }
    )
    first.to_csv(tmp_path / "Monday.csv", index=False)
    second.to_csv(tmp_path / "Tuesday.csv", index=False)

    combined, report = load_cicids2017_dataset(tmp_path, drop_duplicates=True)

    assert report["rows_by_file"] == {"Monday.csv": 4, "Tuesday.csv": 2}
    assert report["source_rows"] == 6
    assert report["combined_rows"] == 5
    assert report["cleaning"]["duplicate_rows_removed"] == 1
    assert set(combined["Label"]) == {"BENIGN", "Attack"}


def test_dataset_loader_rejects_incompatible_feature_schemas(tmp_path):
    pd.DataFrame({"bytes": [1, 2], "Label": ["BENIGN", "Attack"]}).to_csv(
        tmp_path / "Monday.csv", index=False
    )
    pd.DataFrame({"packets": [1, 2], "Label": ["BENIGN", "Attack"]}).to_csv(
        tmp_path / "Tuesday.csv", index=False
    )

    with pytest.raises(DatasetValidationError, match="Incompatible feature schema"):
        load_cicids2017_dataset(tmp_path)
