"""Module 13.2: Input Validation Module."""

from dataclasses import dataclass
import re

from src.config import MAX_WORD_COUNT, MIN_ENGLISH_ALPHA_RATIO, MIN_WORD_COUNT

# Common English function words used as a lightweight offline language check
_COMMON_ENGLISH_WORDS = {
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i",
    "it", "for", "not", "on", "with", "he", "as", "you", "do", "at",
    "this", "but", "his", "by", "from", "they", "we", "say", "her", "she",
    "or", "an", "will", "my", "one", "all", "would", "there", "their", "is",
    "are", "was", "were", "been", "has", "had", "can", "could", "which", "who",
}


@dataclass
class ValidationResult:
    """Result returned by the Input Validation Module."""

    is_valid: bool
    word_count: int
    error_message: str = ""


def _count_words(text: str) -> list[str]:
    """Extract word-like tokens containing at least one letter or digit."""
    return re.findall(r"\b[\w'-]+\b", text, flags=re.UNICODE)


def _is_likely_english(text: str, words: list[str]) -> bool:
    """Check whether the text appears to be predominantly English."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False

    ascii_letters = [ch for ch in letters if ("a" <= ch.lower() <= "z")]
    ascii_ratio = len(ascii_letters) / len(letters)
    if ascii_ratio < MIN_ENGLISH_ALPHA_RATIO:
        return False

    # Require at least a small fraction of common English words for passages >= 20 words
    lower_words = {w.lower() for w in words}
    if len(words) >= 20 and len(lower_words & _COMMON_ENGLISH_WORDS) == 0:
        return False

    return True


def validate_input(
    text: str,
    min_words: int = MIN_WORD_COUNT,
    max_words: int = MAX_WORD_COUNT,
) -> ValidationResult:
    """Validate user-submitted text before preprocessing and model inference."""
    if text is None or not text.strip():
        return ValidationResult(
            is_valid=False,
            word_count=0,
            error_message="Please enter valid text before clicking Analyse.",
        )

    stripped = text.strip()
    alpha_chars = [ch for ch in stripped if ch.isalpha()]
    if not alpha_chars:
        return ValidationResult(
            is_valid=False,
            word_count=0,
            error_message=(
                "Input appears to contain only symbols or numbers. "
                "Please enter meaningful English text."
            ),
        )

    words = _count_words(stripped)
    alpha_words = [w for w in words if any(ch.isalpha() for ch in w)]
    word_count = len(alpha_words)

    if word_count == 0:
        return ValidationResult(
            is_valid=False,
            word_count=0,
            error_message="Please enter valid text containing real words.",
        )

    if not _is_likely_english(stripped, alpha_words):
        return ValidationResult(
            is_valid=False,
            word_count=word_count,
            error_message=(
                "Non-English text detected. Warning: the selected model is trained "
                "for English text only."
            ),
        )

    if word_count < min_words:
        return ValidationResult(
            is_valid=False,
            word_count=word_count,
            error_message=(
                f"Text is too short for reliable analysis ({word_count} words). "
                f"Please enter at least {min_words} words."
            ),
        )

    if word_count > max_words:
        return ValidationResult(
            is_valid=False,
            word_count=word_count,
            error_message=(
                f"Text exceeds the maximum limit ({word_count} words; limit is "
                f"{max_words} words). Please shorten the text."
            ),
        )

    return ValidationResult(is_valid=True, word_count=word_count)
