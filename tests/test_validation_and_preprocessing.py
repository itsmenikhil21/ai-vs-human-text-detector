"""Tests for Input Validation (Module 13.2) and Text Preprocessing (Module 13.3)."""

from src.preprocessing import preprocess_text
from src.validation import validate_input


def _make_english_text(word_count: int) -> str:
    base = (
        "The quick brown fox jumps over the lazy dog while students study "
        "natural language processing and machine learning in the library "
    ).split()
    words = [base[i % len(base)] for i in range(word_count)]
    return " ".join(words) + "."


def test_validate_empty_input() -> None:
    res = validate_input("   \n\t  ")
    assert not res.is_valid
    assert res.word_count == 0
    assert "valid text" in res.error_message.lower()


def test_validate_symbols_only() -> None:
    res = validate_input("12345 !@#$%^&*() 67890")
    assert not res.is_valid
    assert "symbols or numbers" in res.error_message.lower()


def test_validate_too_short() -> None:
    short_text = _make_english_text(20)
    res = validate_input(short_text, min_words=50)
    assert not res.is_valid
    assert res.word_count == 20
    assert "too short" in res.error_message.lower()


def test_validate_too_long() -> None:
    long_text = _make_english_text(2050)
    res = validate_input(long_text, max_words=2000)
    assert not res.is_valid
    assert res.word_count == 2050
    assert "maximum limit" in res.error_message.lower()


def test_validate_non_english() -> None:
    hindi_text = "यह एक परीक्षण वाक्य है जो हिंदी भाषा में लिखा गया है " * 10
    res = validate_input(hindi_text)
    assert not res.is_valid
    assert "english" in res.error_message.lower()


def test_validate_valid_english() -> None:
    text = _make_english_text(60)
    res = validate_input(text)
    assert res.is_valid
    assert res.word_count == 60
    assert res.error_message == ""


def test_preprocess_preserves_style_and_cleans_whitespace() -> None:
    raw = "  Hello,\u200b   World!\r\n\r\n\r\nThis\tis   a  Test.  "
    cleaned = preprocess_text(raw)
    assert cleaned == "Hello, World!\n\nThis is a Test."
    assert "Hello" in cleaned  # capitalization preserved
    assert "!" in cleaned  # punctuation preserved
