# AI vs Human Text Detector

Web-based Natural Language Processing (NLP) and text classification project built in Python and Streamlit, following the MCA Project Synopsis (**Subject Code: KCA 353**, Dr. Virendra Swarup Institute of Computer Studies).

## Features & Architecture

The application implements the 10-stage processing pipeline described in the synopsis:

1. **User Input Module** ([`app.py`](app.py)) — Streamlit web UI with text area, sample loaders, Clear/Analyse buttons, and model selection.
2. **Input Validation Module** ([`src/validation.py`](src/validation.py)) — Checks empty/symbol-only input, English language heuristic, minimum word count (`50`), and maximum word count (`2000`).
3. **Text Preprocessing Module** ([`src/preprocessing.py`](src/preprocessing.py)) — Normalizes Unicode and whitespace while deliberately preserving punctuation and capitalization.
4. **Tokenization Module** ([`src/tokenization.py`](src/tokenization.py)) — Splits long text into `<= 512`-token chunks for RoBERTa and runs NLTK sentence/word tokenization.
5. **Feature Extraction Module** ([`src/features.py`](src/features.py)) — Computes descriptive linguistic features (word count, sentence count, average sentence length, sentence-length std dev, vocabulary richness / TTR, average word length).
6. **AI Detection Module** ([`src/detector.py`](src/detector.py)) —
   - **Primary Model**: Pretrained RoBERTa (`openai-community/roberta-base-openai-detector`) via Hugging Face Transformers & PyTorch.
   - **Baseline Model**: Scikit-learn `TfidfVectorizer` + `LogisticRegression` pipeline.
7. **Classification Module** ([`src/classification.py`](src/classification.py)) — Softmax conversion, chunk probability averaging, and `Uncertain` threshold (`0.60`) handling.
8. **Confidence Score Module** ([`src/confidence.py`](src/confidence.py)) — Reports model confidence (`max(ai_prob, human_prob)`) with explicit calibration and probabilistic disclaimers.
9. **Result & Report Module** ([`src/reporting.py`](src/reporting.py)) — Displays probabilities, linguistic summary, preview, limitations notice, and generates a downloadable `.txt` report.
10. **History & Auth Module** ([`src/database.py`](src/database.py), [`src/auth.py`](src/auth.py)) — Optional SQLite persistence (`USER`, `TEXT_ANALYSIS`, `DETECTION_HISTORY`) with salted PBKDF2 password hashes; guest usage leaves no permanent record.

## Project Structure

```text
ai-vs-human-text-detector/
├── app.py                        # Streamlit web application
├── requirements.txt              # Python dependencies
├── data/
│   └── sample_dataset.csv        # Labelled human & AI samples across writing styles
├── models/                       # Saved baseline model (.joblib) after training
├── scripts/
│   ├── train_baseline.py         # Train TF-IDF + Logistic Regression baseline
│   └── evaluate_models.py        # Evaluate Confusion Matrix, Precision, Recall, F1
├── src/
│   ├── config.py
│   ├── validation.py
│   ├── preprocessing.py
│   ├── tokenization.py
│   ├── features.py
│   ├── detector.py
│   ├── classification.py
│   ├── confidence.py
│   ├── reporting.py
│   ├── pipeline.py
│   ├── auth.py
│   └── database.py
└── tests/
    ├── test_validation_and_preprocessing.py
    ├── test_features_and_classification.py
    └── test_database_and_pipeline.py
```

## Setup & Running

1. **Create and activate a Python 3.10+ virtual environment**:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
3. **Train the Baseline model** (local sample dataset, or `--dataset hc3` with `datasets` installed):
   ```powershell
   python scripts/train_baseline.py
   ```
4. **Run unit tests**:
   ```powershell
   pytest -v
   ```
5. **Evaluate models** (Confusion Matrix, Precision, Recall, F1, per-style breakdown):
   ```powershell
   python scripts/evaluate_models.py
   ```
   Include `--include-roberta` once the pretrained model is cached/accessible.
6. **Launch the Streamlit web app**:
   ```powershell
   streamlit run app.py
   ```

> **Important Note:** AI-text detection is probabilistic and never proof of authorship. Formal or non-native human writing can be flagged as AI (false positive), and edited or newer AI output can appear human-written (false negative). An AI-text detector is also distinct from a plagiarism checker.
