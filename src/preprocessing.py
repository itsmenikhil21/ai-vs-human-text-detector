"""Module 13.3: Text Preprocessing Module."""

import re
import unicodedata


def preprocess_text(text: str) -> str:
    """Clean and normalize text while preserving punctuation and capitalization.

    Aggressive cleaning (such as lowercasing or stop-word removal) is avoided
    because writing-style cues are important evidence for AI-text detection.
    """
    if not text:
        return ""

    # Normalize Unicode representation to fix encoding inconsistencies
    cleaned = unicodedata.normalize("NFKC", text)

    # Normalize line endings to \n
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

    # Remove zero-width and hidden control characters except newline and tab
    cleaned = "".join(
        ch
        for ch in cleaned
        if ch in ("\n", "\t") or unicodedata.category(ch)[0] != "C"
    )

    # Replace tabs and multiple spaces/horizontal whitespace with a single space
    cleaned = re.sub(r"[^\S\n]+", " ", cleaned)

    # Trim spaces around newlines and collapse 3+ newlines into 2
    cleaned = re.sub(r" *\n *", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    return cleaned.strip()
