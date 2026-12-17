"""Central configuration for AI vs Human Text Detector."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

DB_PATH = DATA_DIR / "detector.db"
SAMPLE_DATASET_PATH = DATA_DIR / "sample_dataset.csv"
BASELINE_MODEL_PATH = MODELS_DIR / "baseline_tfidf_logreg.joblib"

# Primary pretrained Transformer model (Synopsis Section 7.1: confirmed after testing
# older GPT-2 detectors like roberta-base-openai-detector against modern AI text)
PRIMARY_MODEL_NAME = "praful1/roberta-ai-detector"
MAX_MODEL_TOKENS = 512
CHUNK_CONTENT_TOKENS = 510  # Reserves 2 positions for <s> and </s>

# Input Validation rules (Synopsis Section 9.2 & Table 9.2)
MIN_WORD_COUNT = 50
MAX_WORD_COUNT = 2000
MIN_ENGLISH_ALPHA_RATIO = 0.75

# Classification threshold (Synopsis Section 9.2 stage 7)
DECISION_THRESHOLD = 0.60

# Output labels (Synopsis Section 4.6, 9.3, Table 12.2)
LABEL_AI = "Likely AI-generated"
LABEL_HUMAN = "Likely human-written"
LABEL_UNCERTAIN = "Uncertain"

# Standard probabilistic & limitations notices (Synopsis Section 4.9, 9.5, 9.8)
PROBABILISTIC_DISCLAIMER = (
    "Detection is probabilistic, not proof. The displayed score is model confidence "
    "from softmax probabilities and not the real-world probability of authorship. "
    "Human-written text (especially formal or non-native English writing) may be "
    "flagged as AI-generated (false positive), and edited or newer AI text may appear "
    "human-written (false negative). Never use this tool as sole evidence of misconduct."
)

PLAGIARISM_NOTE = (
    "Note: An AI-text detector is different from a plagiarism checker. It analyses "
    "writing patterns within the text itself rather than matching against external sources."
)
