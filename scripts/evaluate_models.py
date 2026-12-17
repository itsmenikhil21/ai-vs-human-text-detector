"""Evaluate Baseline and/or RoBERTa detectors (Synopsis Section 9.7).

Reports Confusion Matrix, Precision, Recall, F1-Score, Uncertain count,
and per-style breakdown (formal, informal, non_native, structured).

Usage:
    python scripts/evaluate_models.py
    python scripts/evaluate_models.py --include-roberta
"""

import argparse
from pathlib import Path
import sys

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import LABEL_AI, LABEL_HUMAN, LABEL_UNCERTAIN, SAMPLE_DATASET_PATH  # noqa: E402
from src.detector import BaselineDetector, ModelLoadError, TransformerDetector  # noqa: E402
from src.preprocessing import preprocess_text  # noqa: E402


def evaluate_detector(
    name: str,
    detector: object,
    df: pd.DataFrame,
    threshold: float = 0.60,
) -> None:
    """Evaluate a detector on labelled texts and print metrics."""
    y_true = df["label"].astype(int).tolist()
    binary_preds: list[int] = []
    thresholded_labels: list[str] = []

    for text in df["text"].astype(str):
        cleaned = preprocess_text(text)
        res = detector.predict(cleaned, threshold=threshold)
        thresholded_labels.append(res.predicted_label)
        binary_preds.append(1 if res.ai_probability >= res.human_probability else 0)

    cm = confusion_matrix(y_true, binary_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, binary_preds, average="binary", zero_division=0
    )

    print("=" * 64)
    print(f"EVALUATION REPORT: {name}")
    print("=" * 64)
    print("Confusion Matrix (rows=Actual [Human, AI], cols=Predicted):")
    print(cm)
    print(
        f"\nBinary Metrics (AI=1): Precision={prec:.4f} | Recall={rec:.4f} | F1={f1:.4f}"
    )
    print("\nDetailed Classification Report:")
    print(
        classification_report(
            y_true,
            binary_preds,
            target_names=["Human (0)", "AI (1)"],
            digits=4,
            zero_division=0,
        )
    )

    uncertain_count = sum(1 for lbl in thresholded_labels if lbl == LABEL_UNCERTAIN)
    print(
        f"With threshold {threshold:.2f}: "
        f"{LABEL_AI}={thresholded_labels.count(LABEL_AI)}, "
        f"{LABEL_HUMAN}={thresholded_labels.count(LABEL_HUMAN)}, "
        f"{LABEL_UNCERTAIN}={uncertain_count}"
    )

    if "style" in df.columns:
        print("\nPer-Style Accuracy Breakdown (binary decision):")
        temp = df.copy()
        temp["pred"] = binary_preds
        for style, group in temp.groupby("style"):
            correct = int((group["label"].astype(int) == group["pred"]).sum())
            total = len(group)
            print(f"  - {style:<12}: {correct}/{total} ({correct / total * 100:.1f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AI vs Human detectors.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=SAMPLE_DATASET_PATH,
        help="Path to labelled evaluation CSV (columns: label, text[, style]).",
    )
    parser.add_argument(
        "--include-roberta",
        action="store_true",
        help="Also evaluate the pretrained Hugging Face RoBERTa detector.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.60,
        help="Decision threshold for Uncertain classification.",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    try:
        baseline = BaselineDetector()
        evaluate_detector(
            "TF-IDF + Logistic Regression (Baseline)",
            baseline,
            df,
            threshold=args.threshold,
        )
    except ModelLoadError as exc:
        print(f"[Baseline skipped] {exc}")

    if args.include_roberta:
        try:
            roberta = TransformerDetector()
            evaluate_detector(
                "Pretrained RoBERTa Detector (Primary)",
                roberta,
                df,
                threshold=args.threshold,
            )
        except ModelLoadError as exc:
            print(f"[RoBERTa skipped] {exc}")


if __name__ == "__main__":
    main()
