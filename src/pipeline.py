"""End-to-end 10-stage detection pipeline orchestrator (Synopsis Section 9.2)."""

from typing import Protocol

from src.classification import ClassificationResult
from src.confidence import compute_confidence
from src.config import DECISION_THRESHOLD, MAX_WORD_COUNT, MIN_WORD_COUNT
from src.features import extract_linguistic_features
from src.preprocessing import preprocess_text
from src.reporting import AnalysisOutput, create_analysis_output
from src.validation import ValidationResult, validate_input


class DetectorProtocol(Protocol):
    """Protocol implemented by TransformerDetector and BaselineDetector."""

    def predict(
        self,
        cleaned_text: str,
        threshold: float = DECISION_THRESHOLD,
    ) -> ClassificationResult: ...


def run_detection_pipeline(
    raw_text: str,
    detector: DetectorProtocol,
    model_used: str,
    min_words: int = MIN_WORD_COUNT,
    max_words: int = MAX_WORD_COUNT,
    threshold: float = DECISION_THRESHOLD,
) -> tuple[ValidationResult, AnalysisOutput | None]:
    """Execute validation, preprocessing, feature extraction, inference, and reporting."""
    # Stage 2: Input Validation
    validation = validate_input(raw_text, min_words=min_words, max_words=max_words)
    if not validation.is_valid:
        return validation, None

    # Stage 3: Text Preprocessing
    cleaned_text = preprocess_text(raw_text)

    # Stages 4 & 5: Tokenization (NLTK) + Descriptive Feature Extraction
    features = extract_linguistic_features(cleaned_text)

    # Stages 6 & 7: Model Processing + Classification
    classification = detector.predict(cleaned_text, threshold=threshold)

    # Stage 8: Confidence Calculation
    confidence = compute_confidence(
        ai_probability=classification.ai_probability,
        human_probability=classification.human_probability,
    )

    # Stage 9: Result Generation
    output = create_analysis_output(
        raw_text=raw_text,
        cleaned_text=cleaned_text,
        features=features,
        classification=classification,
        confidence=confidence,
        model_used=model_used,
    )
    return validation, output
