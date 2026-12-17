"""Module 13.5: Feature Extraction Module."""

from dataclasses import dataclass
import numpy as np

from src.tokenization import tokenize_sentences_and_words


@dataclass
class LinguisticFeatures:
    """Descriptive linguistic statistics displayed in the analysis summary."""

    word_count: int
    sentence_count: int
    avg_sentence_length: float
    sentence_length_variation: float
    vocabulary_richness: float
    avg_word_length: float


def extract_linguistic_features(text: str) -> LinguisticFeatures:
    """Compute descriptive linguistic indicators for the analysis summary.

    Note: These values are descriptive only and are not used as proof of authorship.
    """
    sentences, words = tokenize_sentences_and_words(text)
    word_count = len(words)
    sentence_count = len(sentences)

    if word_count == 0:
        return LinguisticFeatures(
            word_count=0,
            sentence_count=0,
            avg_sentence_length=0.0,
            sentence_length_variation=0.0,
            vocabulary_richness=0.0,
            avg_word_length=0.0,
        )

    sentence_lengths: list[int] = []
    for sent in sentences:
        _, sent_words = tokenize_sentences_and_words(sent)
        sentence_lengths.append(len(sent_words))

    if sentence_lengths:
        avg_sentence_length = float(np.mean(sentence_lengths))
        sentence_length_variation = float(np.std(sentence_lengths))
    else:
        avg_sentence_length = float(word_count)
        sentence_length_variation = 0.0

    unique_words = {w.lower() for w in words}
    vocabulary_richness = len(unique_words) / word_count
    avg_word_length = float(np.mean([len(w) for w in words]))

    return LinguisticFeatures(
        word_count=word_count,
        sentence_count=sentence_count,
        avg_sentence_length=round(avg_sentence_length, 2),
        sentence_length_variation=round(sentence_length_variation, 2),
        vocabulary_richness=round(vocabulary_richness, 4),
        avg_word_length=round(avg_word_length, 2),
    )
