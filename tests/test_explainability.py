import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.explainability import ExplanationError, ShapExplainer
from src.prediction import DEFAULT_MODEL_PATH, load_model


@pytest.fixture
def small_fitted_model():
    X = pd.DataFrame(
        {
            "flow_bytes": [10, 12, 14, 90, 92, 94, 11, 91, 13, 89],
            "flow_packets": [1, 2, 1, 9, 8, 10, 1, 9, 2, 8],
        }
    )
    y = ["BENIGN"] * 5 + ["DDoS"] * 5
    model = Pipeline(
        [
            (
                "preprocessor",
                ColumnTransformer(
                    [
                        (
                            "numeric",
                            SimpleImputer(strategy="median"),
                            ["flow_bytes", "flow_packets"],
                        )
                    ]
                ),
            ),
            (
                "classifier",
                RandomForestClassifier(n_estimators=12, random_state=42),
            ),
        ]
    )
    model.fit(X, y)
    return model


def test_shap_explainer_initializes(small_fitted_model):
    engine = ShapExplainer(small_fitted_model)

    assert engine.explainer is not None
    assert engine.feature_names == ["flow_bytes", "flow_packets"]


def test_single_record_explanation_matches_model_and_has_finite_values(
    small_fitted_model,
):
    engine = ShapExplainer(small_fitted_model, top_features=2)
    record = {"flow_packets": 1, "flow_bytes": 10}

    result = engine.explain_record(record)

    assert result["predicted_class"] == small_fitted_model.predict(
        pd.DataFrame([{"flow_bytes": 10, "flow_packets": 1}])
    )[0]
    assert result["status"] in {"benign", "malicious"}
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["confidence_note"].startswith("Uncalibrated")
    assert len(result["top_features"]) == 2
    assert all(np.isfinite(row["shap_value"]) for row in result["top_features"])
    assert result["additivity_difference_from_probability"] == pytest.approx(
        0.0, abs=1e-6
    )


def test_small_batch_explanation_respects_row_limit(small_fitted_model):
    engine = ShapExplainer(small_fitted_model, max_rows=2)
    records = pd.DataFrame(
        {
            "flow_bytes": [10, 92],
            "flow_packets": [1, 9],
        }
    )

    results = engine.explain_records(records)

    assert len(results) == 2
    assert [result["status"] for result in results] == ["benign", "malicious"]
    with pytest.raises(ExplanationError, match="configured limit"):
        engine.explain_records(pd.concat([records, records.iloc[[0]]], ignore_index=True))


def test_feature_names_and_order_match_saved_preprocessor(small_fitted_model):
    engine = ShapExplainer(small_fitted_model, top_features=10)

    assert engine.feature_names == ["flow_bytes", "flow_packets"]
    result = engine.explain_record(
        {"flow_bytes": 91, "flow_packets": 9},
        top_features=1,
    )
    assert len(result["feature_importance_ranking"]) == 1
    assert result["feature_importance_ranking"][0]["feature"] in engine.feature_names
    assert result["chart_data"]["features"] == [
        row["feature"] for row in result["top_features"]
    ]


def test_positive_and_negative_contributions_are_separated(small_fitted_model):
    class MockExplainer:
        expected_value = np.array([0.9, 0.9])

        @staticmethod
        def shap_values(values, check_additivity=False):
            # Test-only fixed explanation output; no values are used as model results.
            return np.array([[[0.1, 0.2], [-0.1, -0.1]]])

    engine = ShapExplainer(small_fitted_model, top_features=2)
    engine.explainer = MockExplainer()
    result = engine.explain_record(
        {"flow_bytes": 91, "flow_packets": 9},
    )

    assert {row["direction"] for row in result["top_features"]} == {"toward", "away"}
    assert len(result["positive_contributions"]) == 1
    assert len(result["negative_contributions"]) == 1
    assert result["chart_data"]["positive"][0] > 0
    assert result["chart_data"]["negative"][1] < 0


def test_multiclass_shap_output_shape_is_supported(small_fitted_model):
    from src.explainability import _normalize_shap_values

    three_class_values = np.arange(2 * 2 * 3, dtype=float).reshape(2, 2, 3)
    normalized = _normalize_shap_values(
        three_class_values,
        sample_count=2,
        feature_count=2,
        class_count=3,
    )

    assert normalized.shape == (2, 2, 3)
    assert np.isfinite(normalized).all()


def test_missing_feature_is_reported_for_explanation(small_fitted_model):
    engine = ShapExplainer(small_fitted_model)

    with pytest.raises(ExplanationError, match="Missing 1 required"):
        engine.explain_record({"flow_bytes": 10})


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.exists(), reason="Saved trained model unavailable")
def test_saved_model_explains_actual_cicids2017_record():
    from pathlib import Path

    from src.data_loader import load_csv

    csv_path = Path("data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")
    if not csv_path.exists():
        pytest.skip("CICIDS2017 raw CSV is not available.")

    model = load_model()
    record = load_csv(csv_path).head(1)
    result = ShapExplainer(model, top_features=5).explain_record(record)

    assert len(model.named_steps["classifier"].classes_) == 15
    assert len(model.named_steps["preprocessor"].feature_names_in_) == 78
    assert result["predicted_class"] == model.predict(
        record.drop(columns=["Label"])
    )[0]
    assert len(result["top_features"]) == 5
    assert all(np.isfinite(row["shap_value"]) for row in result["top_features"])
    assert result["additivity_difference_from_probability"] == pytest.approx(
        0.0, abs=1e-6
    )
