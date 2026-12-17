"""Train the Scikit-learn TF-IDF + Logistic Regression baseline classifier.

Usage:
    python scripts/train_baseline.py
    python scripts/train_baseline.py --dataset hc3 --max-samples 2000
"""

import argparse
from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BASELINE_MODEL_PATH, SAMPLE_DATASET_PATH  # noqa: E402
from src.preprocessing import preprocess_text  # noqa: E402


def load_local_dataset(csv_path: Path = SAMPLE_DATASET_PATH) -> pd.DataFrame:
    """Load the bundled labelled human/AI dataset."""
    df = pd.read_csv(csv_path)
    df["text"] = df["text"].astype(str).map(preprocess_text)
    df["label"] = df["label"].astype(int)
    return df[["text", "label"]]


def load_hc3_dataset(max_samples: int = 2000) -> pd.DataFrame:
    """Load a balanced subset of Hello-SimpleAI/HC3 from Hugging Face datasets."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The 'datasets' package is required for --dataset hc3. "
            "Install it with: pip install datasets"
        ) from exc

    ds = load_dataset("Hello-SimpleAI/HC3", "all", split="train")
    records: list[dict[str, object]] = []
    half = max_samples // 2

    human_count = 0
    ai_count = 0
    for row in ds:
        if human_count < half:
            for ans in row.get("human_answers") or []:
                cleaned = preprocess_text(str(ans))
                if len(cleaned.split()) >= 30:
                    records.append({"text": cleaned, "label": 0})
                    human_count += 1
                    break
        if ai_count < half:
            for ans in row.get("chatgpt_answers") or []:
                cleaned = preprocess_text(str(ans))
                if len(cleaned.split()) >= 30:
                    records.append({"text": cleaned, "label": 1})
                    ai_count += 1
                    break
        if human_count >= half and ai_count >= half:
            break

    return pd.DataFrame(records)


def train_and_save(
    dataset_source: str = "local",
    max_samples: int = 2000,
    output_path: Path = BASELINE_MODEL_PATH,
) -> dict[str, object]:
    """Train the TF-IDF + Logistic Regression pipeline and persist it."""
    if dataset_source == "hc3":
        df = load_hc3_dataset(max_samples=max_samples)
    else:
        df = load_local_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["label"],
        test_size=0.25,
        random_state=42,
        stratify=df["label"],
    )

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=10000,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(
        y_test,
        y_pred,
        target_names=["Human (0)", "AI (1)"],
        digits=4,
        zero_division=0,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "dataset_source": dataset_source,
            "train_size": len(X_train),
            "test_size": len(X_test),
        },
        output_path,
    )

    print(f"Saved baseline model to: {output_path}")
    print(f"Dataset: {dataset_source} | Train: {len(X_train)} | Test: {len(X_test)}")
    print("\nConfusion Matrix (rows=actual [Human, AI], cols=predicted):")
    print(cm)
    print("\nClassification Report:")
    print(report)

    return {
        "model_path": str(output_path),
        "confusion_matrix": cm.tolist(),
        "report": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train TF-IDF + Logistic Regression baseline detector."
    )
    parser.add_argument(
        "--dataset",
        choices=["local", "hc3"],
        default="local",
        help="Dataset source: bundled sample_dataset.csv ('local') or Hello-SimpleAI/HC3 ('hc3').",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=2000,
        help="Maximum samples to load when using --dataset hc3.",
    )
    args = parser.parse_args()
    train_and_save(dataset_source=args.dataset, max_samples=args.max_samples)


if __name__ == "__main__":
    main()
