import joblib
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.prediction import (
    PredictionError,
    load_model,
    predict_batch,
    predict_csv,
    predict_record,
)
from src.threat_scoring import SeverityConfig, score_threat


@pytest.fixture
def fitted_model():
    features = pd.DataFrame(
        {
            "flow_bytes": [10, 12, 14, 90, 92, 94, 11, 91],
            "flow_packets": [1, 2, 1, 9, 8, 10, 1, 9],
        }
    )
    labels = ["BENIGN", "BENIGN", "BENIGN", "DDoS", "DDoS", "DDoS", "BENIGN", "DDoS"]
    preprocessor = ColumnTransformer(
        [
            (
                "numeric",
                SimpleImputer(strategy="median"),
                ["flow_bytes", "flow_packets"],
            )
        ]
    )
    model = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(n_estimators=10, random_state=42),
            ),
        ]
    )
    model.fit(features, labels)
    return model


def test_model_loading_round_trips_saved_pipeline(tmp_path, fitted_model):
    model_path = tmp_path / "model.joblib"
    joblib.dump(fitted_model, model_path)

    loaded = load_model(model_path)

    assert loaded.named_steps["classifier"].classes_.tolist() == ["BENIGN", "DDoS"]
    assert loaded.named_steps["preprocessor"].feature_names_in_.tolist() == [
        "flow_bytes",
        "flow_packets",
    ]


def test_single_record_prediction_returns_class_status_and_confidence(fitted_model):
    result = predict_record(
        {"flow_packets": 1, "flow_bytes": 10},
        model=fitted_model,
    )

    assert result["predicted_class"] == "BENIGN"
    assert result["status"] == "benign"
    assert 0.0 <= result["confidence"] <= 1.0
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)
    assert "not a calibrated" in result["confidence_note"]
    assert set(result["input_features"]) == {"flow_bytes", "flow_packets"}


def test_malicious_record_is_not_a_confirmed_incident(fitted_model):
    result = predict_record(
        {"flow_bytes": 93, "flow_packets": 9},
        model=fitted_model,
    )

    assert result["predicted_class"] == "DDoS"
    assert result["status"] == "malicious"
    assert result["is_confirmed_incident"] is False
    assert result["severity"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}


def test_missing_required_feature_is_reported(fitted_model):
    with pytest.raises(PredictionError, match="Missing 1 required"):
        predict_record({"flow_bytes": 10}, model=fitted_model)


def test_extra_target_and_columns_are_ignored_and_feature_order_restored(fitted_model):
    result = predict_record(
        {
            "Label": "DDoS",
            "extra_note": "not a model feature",
            "flow_packets": 1,
            "flow_bytes": 10,
        },
        model=fitted_model,
    )

    assert result["predicted_class"] == "BENIGN"
    assert result["ignored_columns"] == ["Label", "extra_note"]
    assert list(result["input_features"]) == ["flow_bytes", "flow_packets"]


def test_batch_preserves_rows_and_reports_row_errors(fitted_model):
    records = pd.DataFrame(
        {
            "flow_packets": [1, 9, 2],
            "flow_bytes": [10, 90, "invalid-number"],
            "context": ["first", "second", "third"],
        }
    )

    result = predict_batch(records, model=fitted_model, batch_size=2)

    assert result.processed_records == 3
    assert result.successful_predictions == 2
    assert result.prediction_failures == 1
    assert result.frame["context"].tolist() == ["first", "second", "third"]
    assert result.frame["sentinelai_status"].tolist() == ["benign", "malicious", "error"]
    assert "non-numeric" in result.frame.loc[2, "sentinelai_error"]


def test_csv_batch_prediction_reads_in_chunks(tmp_path, fitted_model):
    csv_path = tmp_path / "traffic.csv"
    pd.DataFrame(
        {
            "flow_bytes": [10, 90, 12],
            "flow_packets": [1, 9, 2],
            "extra": ["a", "b", "c"],
        }
    ).to_csv(csv_path, index=False)

    result = predict_csv(csv_path, model=fitted_model, chunksize=2)

    assert result.processed_records == 3
    assert result.successful_predictions == 3
    assert result.prediction_failures == 0
    assert result.frame["extra"].tolist() == ["a", "b", "c"]
    assert "sentinelai_confidence" in result.frame.columns


def test_severity_benign_and_category_policy(fitted_model):
    benign = score_threat("BENIGN", 0.99)
    mapped_attack = score_threat("DDoS", 0.90)
    unknown_attack = score_threat(
        "Unmapped",
        0.90,
        SeverityConfig(default_malicious_score=30),
    )

    assert benign["severity"] == "LOW"
    assert benign["is_malicious"] is False
    assert benign["is_confirmed_incident"] is False
    assert mapped_attack["severity"] == "CRITICAL"
    assert mapped_attack["baseline_score"] == 70
    assert unknown_attack["severity"] == "MEDIUM"
    assert unknown_attack["baseline_score"] == 30
