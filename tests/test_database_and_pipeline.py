"""Tests for SQLite Database (Chapter 12) and End-to-End Pipeline."""

from pathlib import Path

from src.auth import hash_password, verify_password
from src.classification import ClassificationResult
from src.config import LABEL_AI
from src.database import DatabaseManager
from src.pipeline import run_detection_pipeline


class _FakeDetector:
    def predict(self, cleaned_text: str, threshold: float = 0.60) -> ClassificationResult:
        return ClassificationResult(
            predicted_label=LABEL_AI,
            ai_probability=0.88,
            human_probability=0.12,
            chunks_analyzed=1,
        )


def test_password_hashing_and_verification() -> None:
    hashed = hash_password("SecurePass123")
    assert hashed != "SecurePass123"
    assert verify_password("SecurePass123", hashed)
    assert not verify_password("WrongPass", hashed)


def test_database_user_and_history_lifecycle(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "test_detector.db")

    ok, _, user_id = db.register_user("nikhil", "nikhil@example.com", "secret123")
    assert ok and user_id is not None

    dup_ok, dup_msg, _ = db.register_user("nikhil", "other@example.com", "secret123")
    assert not dup_ok
    assert "already" in dup_msg.lower()

    assert db.authenticate_user("nikhil", "wrongpw") is None
    user = db.authenticate_user("nikhil@example.com", "secret123")
    assert user is not None
    assert user["username"] == "nikhil"

    analysis_id = db.save_analysis(
        user_id=user_id,
        input_text="Sample text saved in history for testing.",
        word_count=7,
        predicted_result=LABEL_AI,
        ai_probability=0.88,
        human_probability=0.12,
        confidence_score=0.88,
    )
    assert analysis_id > 0

    history = db.get_user_history(user_id)
    assert len(history) == 1
    assert history[0]["predicted_result"] == LABEL_AI

    deleted = db.delete_history_record(user_id, history[0]["history_id"])
    assert deleted is True
    assert db.get_user_history(user_id) == []


def test_end_to_end_pipeline_with_fake_detector() -> None:
    text = (
        "Natural language processing allows software systems to analyze human writing "
        "patterns across multiple sentences and paragraphs in academic essays. When "
        "evaluating a longer passage, tokenization converts words into numerical "
        "identifiers that pretrained models can process consistently, producing "
        "probability scores that help teachers and reviewers examine textual "
        "characteristics carefully, transparently, and responsibly."
    )
    validation, output = run_detection_pipeline(
        raw_text=text,
        detector=_FakeDetector(),
        model_used="FakeDetector",
    )
    assert validation.is_valid
    assert output is not None
    assert output.classification.predicted_label == LABEL_AI
    assert output.confidence.confidence_percent == 88.0
    assert output.word_count >= 50
