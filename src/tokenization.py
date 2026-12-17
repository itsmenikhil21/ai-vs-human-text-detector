"""Module 13.4: Tokenization Module."""

import re
from typing import Any

import nltk

from src.config import BASE_DIR, CHUNK_CONTENT_TOKENS

_NLTK_DATA_DIR = BASE_DIR / "nltk_data"
if str(_NLTK_DATA_DIR) not in nltk.data.path:
    nltk.data.path.insert(0, str(_NLTK_DATA_DIR))

_NLTK_READY = False
_NLTK_CHECKED = False


def ensure_nltk_resources() -> bool:
    """Ensure NLTK punkt tokenizer data is available without failing offline."""
    global _NLTK_READY, _NLTK_CHECKED
    if _NLTK_READY:
        return True

    for resource in ("tokenizers/punkt_tab", "tokenizers/punkt"):
        try:
            nltk.data.find(resource)
            _NLTK_READY = True
            _NLTK_CHECKED = True
            return True
        except LookupError:
            continue

    if _NLTK_CHECKED:
        return False
    _NLTK_CHECKED = True

    _NLTK_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for pkg in ("punkt_tab", "punkt"):
        try:
            nltk.download(pkg, download_dir=str(_NLTK_DATA_DIR), quiet=True)
        except Exception:
            pass

    for resource in ("tokenizers/punkt_tab", "tokenizers/punkt"):
        try:
            nltk.data.find(resource)
            _NLTK_READY = True
            return True
        except LookupError:
            continue

    return False


def tokenize_sentences_and_words(text: str) -> tuple[list[str], list[str]]:
    """Split text into sentences and alphabetic/alphanumeric word tokens using NLTK.

    Falls back to a regex splitter if NLTK punkt resources cannot be loaded offline.
    """
    if not text or not text.strip():
        return [], []

    if ensure_nltk_resources():
        try:
            sentences = [s.strip() for s in nltk.sent_tokenize(text) if s.strip()]
            raw_words = nltk.word_tokenize(text)
            words = [w for w in raw_words if any(ch.isalnum() for ch in w)]
            return sentences, words
        except LookupError:
            pass

    # Offline fallback if punkt is unavailable
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    words = re.findall(r"\b[\w'-]+\b", text)
    return sentences, words


def prepare_transformer_chunks(
    text: str,
    tokenizer: Any,
    chunk_size: int = CHUNK_CONTENT_TOKENS,
) -> list[dict[str, list[int]]]:
    """Tokenize text into sub-word IDs and split into <= 512-token chunks."""
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
        return_attention_mask=False,
    )
    token_ids: list[int] = encoded["input_ids"]

    if not token_ids:
        built = tokenizer.build_inputs_with_special_tokens([])
        return [{"input_ids": built, "attention_mask": [1] * len(built)}]

    chunks: list[dict[str, list[int]]] = []
    for start in range(0, len(token_ids), chunk_size):
        slice_ids = token_ids[start : start + chunk_size]
        full_ids = tokenizer.build_inputs_with_special_tokens(slice_ids)
        chunks.append(
            {
                "input_ids": full_ids,
                "attention_mask": [1] * len(full_ids),
            }
        )
    return chunks
