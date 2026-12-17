"""Module 13.8: Confidence Score Module."""

from dataclasses import dataclass

from src.config import PROBABILISTIC_DISCLAIMER


@dataclass
class ConfidenceInfo:
    """Model confidence representation and caution notice."""

    confidence_score: float  # Range [0.5, 1.0]
    confidence_percent: float
    level: str  # High, Moderate, Low
    note: str


def compute_confidence(ai_probability: float, human_probability: float) -> ConfidenceInfo:
    """Prepare the model confidence indicator from the higher class probability."""
    score = max(float(ai_probability), float(human_probability))
    score = min(max(score, 0.0), 1.0)
    percent = round(score * 100.0, 2)

    if score >= 0.85:
        level = "High"
    elif score >= 0.60:
        level = "Moderate"
    else:
        level = "Low"

    return ConfidenceInfo(
        confidence_score=round(score, 4),
        confidence_percent=percent,
        level=level,
        note=PROBABILISTIC_DISCLAIMER,
    )
