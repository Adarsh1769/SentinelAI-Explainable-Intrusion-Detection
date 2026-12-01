"""Transparent heuristic severity scoring for model predictions.

Scores are an operational triage aid, not a calibrated or validated security
risk measurement. Category defaults express an editable priority policy and
must not be interpreted as authoritative attack-impact facts.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping


class Severity(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


@dataclass(frozen=True)
class SeverityConfig:
    """Editable baseline scores and thresholds for triage."""

    benign_label: str = "BENIGN"
    category_scores: Mapping[str, int] = field(
        default_factory=lambda: {
            # Policy defaults prioritize broad attack families for review.
            # They are not claims about the severity of an individual incident.
            "Bot": 55,
            "DDoS": 70,
            "DoS GoldenEye": 70,
            "DoS Hulk": 70,
            "DoS Slowhttptest": 70,
            "DoS slowloris": 70,
            "Heartbleed": 75,
            "Infiltration": 80,
            "PortScan": 40,
            "FTP-Patator": 60,
            "SSH-Patator": 60,
            "Web Attack � Brute Force": 60,
            "Web Attack � Sql Injection": 65,
            "Web Attack � XSS": 60,
        }
    )
    default_malicious_score: int = 50
    confidence_weight: int = 10
    medium_threshold: int = 25
    high_threshold: int = 50
    critical_threshold: int = 75

    def __post_init__(self) -> None:
        scores = [*self.category_scores.values(), self.default_malicious_score]
        if any(not 0 <= score <= 100 for score in scores):
            raise ValueError("Severity baseline scores must be between 0 and 100.")
        if not 0 <= self.confidence_weight <= 100:
            raise ValueError("confidence_weight must be between 0 and 100.")
        if not (
            0 <= self.medium_threshold <= self.high_threshold
            <= self.critical_threshold <= 100
        ):
            raise ValueError("Severity thresholds must be ordered within 0..100.")


def score_threat(
    predicted_class: str,
    confidence: float | None,
    config: SeverityConfig | None = None,
) -> dict:
    """Score one prediction and return an explainable triage result."""
    settings = config or SeverityConfig()
    label = str(predicted_class).strip()

    if label.casefold() == settings.benign_label.casefold():
        return {
            "severity": Severity.LOW.value,
            "score": 0,
            "is_malicious": False,
            "is_confirmed_incident": False,
            "rule": "Predicted benign; no security incident is confirmed.",
            "confidence_contribution": 0,
            "disclaimer": "Severity is a heuristic model-output triage aid, not a validated risk measurement.",
        }

    baseline = settings.category_scores.get(label, settings.default_malicious_score)
    safe_confidence = _validate_confidence(confidence)
    confidence_points = round(settings.confidence_weight * safe_confidence)
    score = min(100, baseline + confidence_points)

    if score >= settings.critical_threshold:
        severity = Severity.CRITICAL
    elif score >= settings.high_threshold:
        severity = Severity.HIGH
    elif score >= settings.medium_threshold:
        severity = Severity.MEDIUM
    else:
        severity = Severity.LOW

    if label in settings.category_scores:
        rule = f"Configured category baseline for '{label}' plus confidence contribution."
    else:
        rule = (
            f"Unmapped predicted category; configured default baseline "
            f"({settings.default_malicious_score}) plus confidence contribution."
        )

    return {
        "severity": severity.value,
        "score": score,
        "is_malicious": True,
        "is_confirmed_incident": False,
        "rule": rule,
        "baseline_score": baseline,
        "confidence_contribution": confidence_points,
        "disclaimer": "Severity is a heuristic model-output triage aid, not a validated risk measurement.",
    }


def _validate_confidence(confidence: float | None) -> float:
    if confidence is None:
        return 0.0
    value = float(confidence)
    if not 0.0 <= value <= 1.0:
        raise ValueError("Prediction confidence must be between 0 and 1.")
    return value
