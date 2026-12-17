"""Module 13.9: Result Generation and Plain-Text Report Module."""

from dataclasses import dataclass
from datetime import datetime

from src.classification import ClassificationResult
from src.confidence import ConfidenceInfo
from src.config import LABEL_AI, LABEL_HUMAN, PLAGIARISM_NOTE
from src.features import LinguisticFeatures


@dataclass
class AnalysisOutput:
    """Unified result object produced at Stage 9 of the system workflow."""

    text_preview: str
    cleaned_text: str
    word_count: int
    features: LinguisticFeatures
    classification: ClassificationResult
    confidence: ConfidenceInfo
    model_used: str
    summary_text: str
    timestamp: str


def build_text_preview(text: str, max_chars: int = 300) -> str:
    """Return a readable preview of the submitted text."""
    stripped = text.strip()
    if len(stripped) <= max_chars:
        return stripped
    return stripped[:max_chars].rstrip() + "..."


def build_analysis_summary(
    classification: ClassificationResult,
    confidence: ConfidenceInfo,
    features: LinguisticFeatures,
) -> str:
    """Create a plain-language explanation of the classification and features."""
    if classification.predicted_label == LABEL_AI:
        verdict_desc = (
            "The model detected statistical and stylistic patterns commonly "
            "associated with AI-generated writing."
        )
    elif classification.predicted_label == LABEL_HUMAN:
        verdict_desc = (
            "The model found writing patterns closer to human-authored text."
        )
    else:
        verdict_desc = (
            "Neither class reached the decision threshold, so the outcome is "
            "marked as Uncertain."
        )

    return (
        f"{verdict_desc} Model confidence is {confidence.confidence_percent:.2f}% "
        f"({confidence.level}), analysed across {classification.chunks_analyzed} "
        f"chunk(s). The passage has {features.word_count} words across "
        f"{features.sentence_count} sentence(s), with an average sentence length "
        f"of {features.avg_sentence_length} words (std dev {features.sentence_length_variation}) "
        f"and vocabulary richness of {features.vocabulary_richness:.2f}. "
        f"{confidence.note}"
    )


def generate_plain_text_report(result: AnalysisOutput) -> str:
    """Format all Table 14.1 outputs into a downloadable plain-text report."""
    ai_pct = result.classification.ai_probability * 100.0
    human_pct = result.classification.human_probability * 100.0

    lines = [
        "=" * 64,
        "AI vs HUMAN TEXT DETECTOR - ANALYSIS REPORT",
        "=" * 64,
        f"Generated At       : {result.timestamp}",
        f"Model Used         : {result.model_used}",
        f"Chunks Analysed    : {result.classification.chunks_analyzed}",
        "",
        "--- CLASSIFICATION RESULT ---",
        f"Final Classification : {result.classification.predicted_label}",
        f"AI-Generated Score   : {ai_pct:.2f}%",
        f"Human-Written Score  : {human_pct:.2f}%",
        f"Model Confidence     : {result.confidence.confidence_percent:.2f}% ({result.confidence.level})",
        "",
        "--- TEXT & LINGUISTIC SUMMARY ---",
        f"Total Word Count          : {result.word_count}",
        f"Sentence Count            : {result.features.sentence_count}",
        f"Average Sentence Length   : {result.features.avg_sentence_length} words",
        f"Sentence Length Variation : {result.features.sentence_length_variation} (std dev)",
        f"Vocabulary Richness (TTR) : {result.features.vocabulary_richness:.4f}",
        f"Average Word Length       : {result.features.avg_word_length} characters",
        "",
        "--- SUBMITTED TEXT PREVIEW ---",
        result.text_preview,
        "",
        "--- ANALYSIS SUMMARY & IMPORTANT NOTICE ---",
        result.summary_text,
        "",
        PLAGIARISM_NOTE,
        "=" * 64,
    ]
    return "\n".join(lines)


def create_analysis_output(
    raw_text: str,
    cleaned_text: str,
    features: LinguisticFeatures,
    classification: ClassificationResult,
    confidence: ConfidenceInfo,
    model_used: str,
) -> AnalysisOutput:
    """Assemble the complete Stage 9 AnalysisOutput object."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    preview = build_text_preview(cleaned_text or raw_text)
    summary = build_analysis_summary(classification, confidence, features)
    return AnalysisOutput(
        text_preview=preview,
        cleaned_text=cleaned_text,
        word_count=features.word_count,
        features=features,
        classification=classification,
        confidence=confidence,
        model_used=model_used,
        summary_text=summary,
        timestamp=timestamp,
    )
