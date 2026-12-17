"""Tests for Tokenization, Feature Extraction, Classification, Confidence, and Reporting."""

from src.classification import classify_from_chunk_logits
from src.confidence import compute_confidence
from src.config import LABEL_AI, LABEL_HUMAN, LABEL_UNCERTAIN
from src.detector import resolve_label_indices
from src.features import extract_linguistic_features
from src.reporting import create_analysis_output, generate_plain_text_report
from src.tokenization import prepare_transformer_chunks


class _DummyTokenizer:
    def __call__(self, text, add_special_tokens=False, truncation=False, return_attention_mask=False):
        tokens = list(range(len(text.split())))
        return {"input_ids": tokens}

    def build_inputs_with_special_tokens(self, token_ids):
        return [0] + list(token_ids) + [2]


def test_prepare_transformer_chunks_splits_long_input() -> None:
    tok = _DummyTokenizer()
    text = " ".join(["word"] * 1050)
    chunks = prepare_transformer_chunks(text, tok, chunk_size=510)
    assert len(chunks) == 3
    assert len(chunks[0]["input_ids"]) == 512
    assert len(chunks[1]["input_ids"]) == 512
    assert len(chunks[2]["input_ids"]) == 32


def test_extract_linguistic_features() -> None:
    text = "Short sentence. Another much longer sentence with varied words here!"
    feats = extract_linguistic_features(text)
    assert feats.sentence_count == 2
    assert feats.word_count == 10
    assert feats.avg_sentence_length == 5.0
    assert feats.sentence_length_variation > 0.0
    assert 0.0 < feats.vocabulary_richness <= 1.0


def test_classify_from_chunk_logits_ai_human_uncertain() -> None:
    ai_res = classify_from_chunk_logits([(-2.0, 2.0), (-1.5, 1.5)], threshold=0.60)
    assert ai_res.predicted_label == LABEL_AI
    assert ai_res.ai_probability > 0.8
    assert ai_res.chunks_analyzed == 2

    human_res = classify_from_chunk_logits([(2.0, -2.0)], threshold=0.60)
    assert human_res.predicted_label == LABEL_HUMAN
    assert human_res.human_probability > 0.8

    uncertain_res = classify_from_chunk_logits([(0.1, 0.0), (0.0, 0.1)], threshold=0.60)
    assert uncertain_res.predicted_label == LABEL_UNCERTAIN


def test_resolve_label_indices() -> None:
    assert resolve_label_indices({0: "Real", 1: "Fake"}) == (0, 1)
    assert resolve_label_indices({0: "Fake", 1: "Real"}) == (1, 0)
    assert resolve_label_indices({0: "Human", 1: "AI"}) == (0, 1)


def test_confidence_and_plain_text_report() -> None:
    cls_res = classify_from_chunk_logits([(-1.2, 1.2)], threshold=0.60)
    conf = compute_confidence(cls_res.ai_probability, cls_res.human_probability)
    feats = extract_linguistic_features("This is one test sentence. Here is another one.")
    output = create_analysis_output(
        raw_text="This is one test sentence. Here is another one.",
        cleaned_text="This is one test sentence. Here is another one.",
        features=feats,
        classification=cls_res,
        confidence=conf,
        model_used="Test Model",
    )
    report = generate_plain_text_report(output)
    assert "AI vs HUMAN TEXT DETECTOR - ANALYSIS REPORT" in report
    assert "Likely AI-generated" in report
    assert "Model Confidence" in report
    assert "different from a plagiarism checker" in report.lower()
