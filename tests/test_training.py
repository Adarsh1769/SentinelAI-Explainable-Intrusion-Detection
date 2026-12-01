import pandas as pd
from sklearn.dummy import DummyClassifier

from src.evaluation import evaluate_classifier
from src.train_model import stratified_cap


def test_stratified_cap_keeps_rare_class_records_and_all_labels():
    frame = pd.DataFrame(
        {
            "feature": range(110),
            "Label": ["BENIGN"] * 100 + ["CommonAttack"] * 8 + ["RareAttack"] * 2,
        }
    )

    sampled, report = stratified_cap(
        frame,
        "Label",
        max_rows=20,
        rare_class_keep_all_threshold=2,
    )

    assert len(sampled) == 20
    assert set(sampled["Label"]) == {"BENIGN", "CommonAttack", "RareAttack"}
    assert int((sampled["Label"] == "RareAttack").sum()) == 2
    assert report["applied"] is True


def test_evaluation_reports_support_for_each_class():
    X = pd.DataFrame({"feature": [0, 1, 2, 3]})
    y = pd.Series(["BENIGN", "BENIGN", "Attack", "Attack"])
    estimator = DummyClassifier(strategy="most_frequent").fit(X, y)

    result = evaluate_classifier(
        estimator,
        X,
        y,
        labels=["BENIGN", "Attack", "NotInTest"],
    )

    assert result["support"] == 4
    assert result["class_metrics"]["BENIGN"]["support"] == 2
    assert result["class_metrics"]["Attack"]["support"] == 2
    assert result["class_metrics"]["NotInTest"]["support"] == 0
    assert result["class_metrics"]["NotInTest"]["evaluated"] is False
    assert len(result["confusion_matrix"]) == 3
