"""Module 13.6: AI Detection Module (Primary RoBERTa & Baseline Scikit-learn)."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.classification import ClassificationResult, apply_decision_threshold, classify_from_chunk_logits
from src.config import BASELINE_MODEL_PATH, DECISION_THRESHOLD, PRIMARY_MODEL_NAME
from src.tokenization import prepare_transformer_chunks


class ModelLoadError(RuntimeError):
    """Raised when a detection model or tokenizer cannot be loaded."""


def resolve_label_indices(id2label: dict[Any, str] | None) -> tuple[int, int]:
    """Identify (human_index, ai_index) from a Hugging Face model's id2label map."""
    if not id2label:
        return 0, 1

    human_idx = None
    ai_idx = None
    for raw_idx, raw_name in id2label.items():
        idx = int(raw_idx)
        name = str(raw_name).strip().lower()
        if any(k in name for k in ("real", "human")):
            human_idx = idx
        elif any(k in name for k in ("fake", "ai", "generated", "machine", "gpt")):
            ai_idx = idx

    if human_idx is not None and ai_idx is not None and human_idx != ai_idx:
        return human_idx, ai_idx

    # Fallback for generic LABEL_0 / LABEL_1 models
    return 0, 1


class TransformerDetector:
    """Pretrained RoBERTa-based AI vs Human text detector."""

    def __init__(self, model_name: str = PRIMARY_MODEL_NAME) -> None:
        self.model_name = model_name
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ModelLoadError(
                "PyTorch or Hugging Face Transformers is not installed. "
                "Please install dependencies from requirements.txt."
            ) from exc

        try:
            self._torch = torch
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self.model.to(self.device)
            self.model.eval()
            self.human_idx, self.ai_idx = resolve_label_indices(
                getattr(self.model.config, "id2label", None)
            )
        except Exception as exc:
            raise ModelLoadError(
                f"Unable to load pretrained model '{model_name}'. "
                "Please check internet connectivity for first-time download or verify "
                "the local Hugging Face cache."
            ) from exc

    def predict(
        self,
        cleaned_text: str,
        threshold: float = DECISION_THRESHOLD,
    ) -> ClassificationResult:
        """Run chunked transformer inference and return ClassificationResult."""
        chunks = prepare_transformer_chunks(cleaned_text, self.tokenizer)
        chunk_logits: list[tuple[float, float]] = []

        with self._torch.no_grad():
            for chunk in chunks:
                input_ids = self._torch.tensor([chunk["input_ids"]], device=self.device)
                attention_mask = self._torch.tensor(
                    [chunk["attention_mask"]], device=self.device
                )
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits[0].detach().cpu().numpy()
                chunk_logits.append(
                    (float(logits[self.human_idx]), float(logits[self.ai_idx]))
                )

        return classify_from_chunk_logits(chunk_logits, threshold=threshold)


class BaselineDetector:
    """Scikit-learn TF-IDF + Logistic Regression baseline detector."""

    def __init__(self, model_path: Path = BASELINE_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise ModelLoadError(
                f"Baseline model file not found at '{self.model_path}'. "
                "Run 'python scripts/train_baseline.py' to train and save it."
            )
        try:
            bundle = joblib.load(self.model_path)
            self.pipeline = bundle["pipeline"]
            self.classes_ = list(self.pipeline.classes_)
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load baseline model from '{self.model_path}'."
            ) from exc

        # Expect binary labels 0 = human, 1 = AI (or 'human'/'ai')
        if 1 in self.classes_ and 0 in self.classes_:
            self.human_idx = self.classes_.index(0)
            self.ai_idx = self.classes_.index(1)
        elif "ai" in [str(c).lower() for c in self.classes_]:
            lowered = [str(c).lower() for c in self.classes_]
            self.ai_idx = lowered.index("ai")
            self.human_idx = 1 - self.ai_idx
        else:
            self.human_idx, self.ai_idx = 0, 1

    def predict(
        self,
        cleaned_text: str,
        threshold: float = DECISION_THRESHOLD,
    ) -> ClassificationResult:
        """Run TF-IDF + Logistic Regression inference and return ClassificationResult."""
        probs = self.pipeline.predict_proba([cleaned_text])[0]
        human_prob = float(np.clip(probs[self.human_idx], 0.0, 1.0))
        ai_prob = float(np.clip(probs[self.ai_idx], 0.0, 1.0))

        total = human_prob + ai_prob
        if total > 0:
            human_prob /= total
            ai_prob /= total

        label = apply_decision_threshold(ai_prob, human_prob, threshold=threshold)
        return ClassificationResult(
            predicted_label=label,
            ai_probability=round(ai_prob, 4),
            human_probability=round(human_prob, 4),
            chunks_analyzed=1,
        )
