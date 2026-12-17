"""Module 13.7: Classification Module."""

from dataclasses import dataclass
import numpy as np

from src.config import DECISION_THRESHOLD, LABEL_AI, LABEL_HUMAN, LABEL_UNCERTAIN


@dataclass
class ClassificationResult:
    """Output of softmax probability conversion and threshold classification."""

    predicted_label: str
    ai_probability: float
    human_probability: float
    chunks_analyzed: int


def softmax(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable softmax probabilities for a 1D or 2D array of logits."""
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


def classify_from_chunk_logits(
    chunk_logits: list[tuple[float, float]],
    threshold: float = DECISION_THRESHOLD,
) -> ClassificationResult:
    """Convert (human_logit, ai_logit) pairs into averaged probabilities and label."""
    if not chunk_logits:
        raise ValueError("At least one chunk logit pair is required for classification.")

    logits_arr = np.array(chunk_logits, dtype=np.float64)
    probs = softmax(logits_arr)

    avg_human_prob = float(np.mean(probs[:, 0]))
    avg_ai_prob = float(np.mean(probs[:, 1]))

    # Re-normalize defensively to guard against floating-point drift
    total = avg_human_prob + avg_ai_prob
    if total > 0:
        avg_human_prob /= total
        avg_ai_prob /= total

    label = apply_decision_threshold(avg_ai_prob, avg_human_prob, threshold=threshold)

    return ClassificationResult(
        predicted_label=label,
        ai_probability=round(avg_ai_prob, 4),
        human_probability=round(avg_human_prob, 4),
        chunks_analyzed=len(chunk_logits),
    )


def apply_decision_threshold(
    ai_probability: float,
    human_probability: float,
    threshold: float = DECISION_THRESHOLD,
) -> str:
    """Apply decision threshold; return Uncertain when neither class meets threshold."""
    if ai_probability >= threshold and ai_probability > human_probability:
        return LABEL_AI
    if human_probability >= threshold and human_probability > ai_probability:
        return LABEL_HUMAN
    return LABEL_UNCERTAIN
