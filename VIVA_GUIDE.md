# College Viva Preparation Guide — AI vs Human Text Detector (KCA 353)

**Student:** Nikhil Khatri (`2500470140037`)  
**Programme:** MCA (2025–2027), Dr. Virendra Swarup Institute of Computer Studies  
**Guide / HOD:** Mr. Rahul Agnihotri

---

## 1. 60-Second Project Pitch (Opening Answer)

> "My project is **AI vs Human Text Detector**, a web-based NLP application built with Python and Streamlit. It takes an English passage (50 to 2000 words), validates and cleans it while keeping writing-style cues like punctuation and capitalization, extracts descriptive linguistic statistics using NLTK, and classifies the passage using a pretrained **RoBERTa** Transformer model (`openai-community/roberta-base-openai-detector`) alongside a **Scikit-learn TF-IDF + Logistic Regression** baseline. It converts model logits to softmax probabilities, applies a `0.60` decision threshold to return `Likely AI-generated`, `Likely human-written`, or `Uncertain`, displays model confidence with a probabilistic disclaimer, lets users download a `.txt` report, and optionally stores detection history in SQLite for registered users."

---

## 2. Architecture & Code Walkthrough (10 Stages / Modules)

| Stage / Module | File & Key Symbol | What It Does |
| :--- | :--- | :--- |
| 1. User Input | `app.py` (`render_detector_tab`) | Streamlit text area, sample loaders, `Analyse` & `Clear` buttons, model selector |
| 2. Input Validation | `src/validation.py` (`validate_input`) | Rejects empty text, symbol/number-only input, non-English text, `< 50` or `> 2000` words |
| 3. Text Preprocessing | `src/preprocessing.py` (`preprocess_text`) | Unicode `NFKC` normalization, removes control chars & extra spaces, **preserves** punctuation & casing |
| 4. Tokenization | `src/tokenization.py` (`prepare_transformer_chunks`, `tokenize_sentences_and_words`) | Splits long text into `<= 512`-token chunks (`510` content + `2` special tokens) for RoBERTa; NLTK sentence/word splitting |
| 5. Feature Extraction | `src/features.py` (`extract_linguistic_features`) | Word count, sentence count, avg sentence length, sentence-length std dev, vocabulary richness (TTR), avg word length |
| 6. AI Detection | `src/detector.py` (`TransformerDetector`, `BaselineDetector`) | Runs RoBERTa inference (`torch.no_grad()`) or TF-IDF + Logistic Regression |
| 7. Classification | `src/classification.py` (`classify_from_chunk_logits`) | Softmax over logits, averages probabilities across chunks, applies `0.60` threshold for `Uncertain` |
| 8. Confidence Score | `src/confidence.py` (`compute_confidence`) | Reports `max(ai_prob, human_prob)` as `High` (`>=0.85`), `Moderate` (`>=0.60`), or `Low`, with caution note |
| 9. Reporting | `src/reporting.py` (`generate_plain_text_report`) | Builds preview, summary, limitations notice, and downloadable `.txt` report |
| 10. History & Auth | `src/database.py` (`DatabaseManager`), `src/auth.py` (`hash_password`) | SQLite tables `USER`, `TEXT_ANALYSIS`, `DETECTION_HISTORY`; salted PBKDF2-SHA256 passwords; guest mode stores nothing |

---

## 3. Database Schema (SQLite — `data/detector.db`)

- **`USER`**: `user_id` (PK), `username` (UNIQUE), `email` (UNIQUE), `password_hash`, `created_at`
- **`TEXT_ANALYSIS`**: `analysis_id` (PK), `user_id` (FK -> `USER`), `input_text`, `word_count`, `predicted_result`, `ai_probability`, `human_probability`, `confidence_score`, `analysis_date`
- **`DETECTION_HISTORY`**: `history_id` (PK), `analysis_id` (FK -> `TEXT_ANALYSIS`), `user_id` (FK -> `USER`), `analysis_timestamp`

---

## 4. Observed Results from Our Implementation

- **Unit Tests (`pytest -v`)**: **15 / 15 tests passed** (`6.22s`).
- **Baseline Model (`scripts/train_baseline.py`)**:
  - Trained on `data/sample_dataset.csv` (`18` train / `6` test): **83.33% test accuracy** (Human F1 `0.8000`, AI F1 `0.8571`).
- **Model Comparison (`scripts/evaluate_models.py --include-roberta` on 24 samples)**:
  - **TF-IDF + Logistic Regression (Baseline)**: Accuracy `95.83%`, AI Precision `0.9231`, AI Recall `1.0000`, AI F1 `0.9600`.
  - **Pretrained RoBERTa (`roberta-base-openai-detector`)**: Accuracy `54.17%`, Human Recall `1.0000` (`12/12`), AI Precision `1.0000`, AI Recall `0.0833` (`1/12`).
  - *Viva insight:* This experimentally confirms why Section 7.1 & 9.8 of the synopsis state that older detectors (trained on older GPT-2 outputs) miss newer LLM text (high false negatives), which is why ongoing retraining and careful interpretation are essential.

---

## 5. Top Viva Questions & Strong Answers

**Q1. Why didn't you remove stop-words or lowercase everything during preprocessing?**  
Because in AI-text detection, punctuation, capitalization, sentence structure, and function-word usage carry important stylistic signals. Aggressive cleaning destroys that evidence. (In `src/preprocessing.py`, we only normalize Unicode and extra whitespace.)

**Q2. How does your system handle texts longer than 512 tokens?**  
RoBERTa accepts at most `512` tokens. In `src/tokenization.py` (`prepare_transformer_chunks`), we tokenize without special tokens, slice into chunks of `510` tokens, wrap each chunk with `<s>` and `</s>`, run inference on every chunk, and average the softmax probabilities across all chunks (`src/classification.py`).

**Q3. Why did you include an `Uncertain` label instead of always picking AI or Human?**  
When the two probabilities are close (neither reaches the decision threshold of `0.60`), forcing a binary decision increases false accusations. Returning `Uncertain` communicates ambiguity honestly.

**Q4. Is "90% Model Confidence" the same as a 90% real-world chance that the text is AI?**  
No. It is the softmax output from the model, which depends on the training dataset and can be overconfident on out-of-distribution text. That is why the UI labels it **Model Confidence** and displays a calibration disclaimer (`src/confidence.py`).

**Q5. How is this different from a plagiarism checker?**  
A plagiarism checker compares text against external databases/web pages to find copied passages. An AI detector checks internal statistical and stylistic writing patterns without searching external sources. Human text can be plagiarized, and AI text can be non-plagiarized.

**Q6. Why did `roberta-base-openai-detector` score lower than your TF-IDF baseline on modern sample texts?**  
`roberta-base-openai-detector` was originally trained on GPT-2 outputs, so it struggles with newer, fluent LLM styles (false negatives), whereas it achieved 100% accuracy (`12/12`) on the human samples. Meanwhile, the TF-IDF + Logistic Regression baseline was fit on the local sample style. In production, the RoBERTa model should be fine-tuned on modern corpora like `HC3` (`scripts/train_baseline.py --dataset hc3` already supports loading `Hello-SimpleAI/HC3`).

**Q7. How are user passwords and guest privacy handled?**  
Guests are processed purely in memory—nothing is written to SQLite. Registered users' passwords are never stored in plaintext; `src/auth.py` uses `hashlib.pbkdf2_hmac` (SHA-256, `200,000` iterations) with a random 16-byte salt per user, and users can delete saved history records anytime.

**Q8. What happens in `src/detector.py` with `resolve_label_indices`?**  
Different Hugging Face models map `0` and `1` differently (`roberta-base-openai-detector` uses `0=Fake/AI, 1=Real/Human`). `resolve_label_indices` inspects `model.config.id2label` dynamically so AI and Human scores are never accidentally swapped.

---

## 6. Live Demo Checklist (3 Minutes)

1. Open `http://localhost:8501` in your browser.
2. **Test Validation**: Enter fewer than 50 words and click **Analyse** -> show the minimum-word validation message.
3. **Test Human vs AI**: Click **Load Sample Human Text** -> **Analyse** -> show probabilities, linguistic summary, and download `.txt` report. Repeat with **Load Sample AI Text** and switch between **Pretrained RoBERTa** and **Baseline**.
4. **Test Account & History**: Register/Login in the sidebar -> run one analysis -> open **Detection History** tab -> show saved record and **Delete Record**.
5. **Show Tests in Terminal** (optional): `.\.venv\Scripts\python.exe -m pytest -v` (`15 passed`).
