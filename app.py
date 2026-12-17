"""Streamlit Web Application: AI vs Human Text Detector.

Implements the 10-stage processing pipeline, primary RoBERTa & baseline
TF-IDF + Logistic Regression detectors, downloadable plain-text reports,
and optional SQLite user account & history management.
"""

from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    BASELINE_MODEL_PATH,
    DECISION_THRESHOLD,
    LABEL_AI,
    LABEL_HUMAN,
    MAX_WORD_COUNT,
    MIN_WORD_COUNT,
    PLAGIARISM_NOTE,
    PRIMARY_MODEL_NAME,
    PROBABILISTIC_DISCLAIMER,
)
from src.database import DatabaseError, DatabaseManager  # noqa: E402
from src.detector import BaselineDetector, ModelLoadError, TransformerDetector  # noqa: E402
from src.pipeline import run_detection_pipeline  # noqa: E402
from src.reporting import AnalysisOutput, generate_plain_text_report  # noqa: E402

SAMPLE_HUMAN_TEXT = (
    "When I first started cooking on my own in a hostel room, I burned almost every "
    "batch of rice because I kept checking my phone instead of watching the stove. "
    "Eventually I learned to set a timer on my watch and keep a small bottle of ghee "
    "nearby. Even now, whenever friends visit on weekends, we laugh about those early "
    "kitchen disasters while eating surprisingly decent homemade dinner together."
)

SAMPLE_AI_TEXT = (
    "Artificial intelligence has rapidly transformed modern industries by automating "
    "repetitive tasks and enabling data-driven decision making across healthcare, "
    "finance, and education. Furthermore, advancements in machine learning algorithms "
    "allow organizations to analyze vast datasets efficiently, uncover hidden patterns, "
    "and deliver personalized experiences to users while continuously improving "
    "operational productivity and long-term strategic outcomes."
)

st.set_page_config(
    page_title="AI vs Human Text Detector",
    page_icon="🔍",
    layout="wide",
)


@st.cache_resource
def get_db_manager() -> DatabaseManager:
    """Initialize and cache the SQLite DatabaseManager."""
    return DatabaseManager()


@st.cache_resource
def get_transformer_detector() -> TransformerDetector:
    """Load and cache the primary RoBERTa detector in memory."""
    return TransformerDetector(PRIMARY_MODEL_NAME)


@st.cache_resource
def get_baseline_detector() -> BaselineDetector:
    """Load and cache the TF-IDF + Logistic Regression baseline detector."""
    if BASELINE_MODEL_PATH.exists():
        try:
            return BaselineDetector(BASELINE_MODEL_PATH)
        except ModelLoadError:
            pass

    try:
        from scripts.train_baseline import train_and_save

        train_and_save(dataset_source="local", output_path=BASELINE_MODEL_PATH)
        return BaselineDetector(BASELINE_MODEL_PATH)
    except Exception as exc:
        raise ModelLoadError(
            f"Baseline model missing and auto-training failed: {exc}"
        ) from exc


def init_session_state() -> None:
    """Initialize required Streamlit session keys."""
    if "user" not in st.session_state:
        st.session_state["user"] = None
    if "text_input" not in st.session_state:
        st.session_state["text_input"] = ""
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None
    if "last_db_status" not in st.session_state:
        st.session_state["last_db_status"] = None


def render_sidebar(db: DatabaseManager | None) -> tuple[str, float]:
    """Render sidebar controls: model choice, threshold, and user account."""
    st.sidebar.title("Settings & Account")

    model_choice = st.sidebar.radio(
        "Detection Model",
        options=[
            "Pretrained RoBERTa (Primary)",
            "TF-IDF + Logistic Regression (Baseline)",
        ],
        help=(
            "Primary model uses Hugging Face 'roberta-base-openai-detector'. "
            "Baseline uses Scikit-learn TF-IDF + Logistic Regression."
        ),
    )

    threshold = st.sidebar.slider(
        "Uncertain Decision Threshold",
        min_value=0.50,
        max_value=0.80,
        value=DECISION_THRESHOLD,
        step=0.05,
        help="If neither class probability meets this threshold, result is 'Uncertain'.",
    )

    st.sidebar.divider()
    st.sidebar.subheader("User Account (Optional)")

    if db is None:
        st.sidebar.warning("Database unavailable. Running in temporary guest mode.")
        return model_choice, threshold

    user = st.session_state.get("user")
    if user:
        st.sidebar.success(f"Logged in as **{user['username']}**")
        st.sidebar.caption(user["email"])
        if st.sidebar.button("Log Out", use_container_width=True):
            st.session_state["user"] = None
            st.rerun()
    else:
        st.sidebar.info("Guest Mode: analyses are processed in memory and not saved.")
        auth_tab_login, auth_tab_reg = st.sidebar.tabs(["Login", "Register"])

        with auth_tab_login:
            with st.form("login_form"):
                identifier = st.text_input("Username or Email")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button("Login", use_container_width=True)
                if submitted:
                    try:
                        authed = db.authenticate_user(identifier, password)
                    except DatabaseError as exc:
                        st.error(str(exc))
                        authed = None
                    if authed:
                        st.session_state["user"] = authed
                        st.rerun()
                    else:
                        st.error("Invalid username/email or password.")

        with auth_tab_reg:
            with st.form("register_form"):
                reg_user = st.text_input("Username")
                reg_email = st.text_input("Email")
                reg_pw = st.text_input("Password (min 6 chars)", type="password")
                reg_pw2 = st.text_input("Confirm Password", type="password")
                reg_sub = st.form_submit_button("Create Account", use_container_width=True)
                if reg_sub:
                    if reg_pw != reg_pw2:
                        st.error("Passwords do not match.")
                    else:
                        try:
                            ok, msg, _ = db.register_user(reg_user, reg_email, reg_pw)
                            if ok:
                                st.success(msg)
                            else:
                                st.error(msg)
                        except DatabaseError as exc:
                            st.error(str(exc))

    return model_choice, threshold


def render_result(result: AnalysisOutput, db_status: tuple[str, str] | None) -> None:
    """Render all Table 14.1 outputs and the downloadable report button."""
    st.subheader("Detection Result")

    label = result.classification.predicted_label
    if label == LABEL_AI:
        st.error(f"**Final Classification:** {label}")
    elif label == LABEL_HUMAN:
        st.success(f"**Final Classification:** {label}")
    else:
        st.warning(f"**Final Classification:** {label}")

    if db_status:
        kind, msg = db_status
        if kind == "success":
            st.caption(msg)
        elif kind == "warning":
            st.warning(msg)

    ai_pct = result.classification.ai_probability * 100.0
    human_pct = result.classification.human_probability * 100.0

    col_ai, col_human, col_conf = st.columns(3)
    with col_ai:
        st.metric("AI-Generated Probability", f"{ai_pct:.2f}%")
        st.progress(min(max(result.classification.ai_probability, 0.0), 1.0))
    with col_human:
        st.metric("Human-Written Probability", f"{human_pct:.2f}%")
        st.progress(min(max(result.classification.human_probability, 0.0), 1.0))
    with col_conf:
        st.metric(
            "Model Confidence",
            f"{result.confidence.confidence_percent:.2f}%",
            delta=result.confidence.level,
            delta_color="off",
        )
        st.caption("Softmax model confidence (not real-world probability).")

    st.divider()

    col_left, col_right = st.columns([1.2, 1])
    with col_left:
        st.markdown("#### Submitted Text Preview")
        st.info(result.text_preview)
        st.caption(
            f"Total word count: **{result.word_count}** | "
            f"Model: **{result.model_used}** | "
            f"Chunks analysed: **{result.classification.chunks_analyzed}**"
        )

    with col_right:
        st.markdown("#### Linguistic Feature Summary")
        feat = result.features
        f_col1, f_col2 = st.columns(2)
        f_col1.metric("Word Count", feat.word_count)
        f_col2.metric("Sentence Count", feat.sentence_count)
        f_col1.metric("Avg Sentence Length", f"{feat.avg_sentence_length} words")
        f_col2.metric("Sentence Length Std Dev", feat.sentence_length_variation)
        f_col1.metric("Vocabulary Richness (TTR)", f"{feat.vocabulary_richness:.4f}")
        f_col2.metric("Avg Word Length", f"{feat.avg_word_length} chars")

    st.markdown("#### Analysis Summary & Limitations Notice")
    st.write(result.summary_text)
    st.caption(PLAGIARISM_NOTE)

    report_text = generate_plain_text_report(result)
    st.download_button(
        label="Download Plain-Text Report (.txt)",
        data=report_text,
        file_name="ai_vs_human_report.txt",
        mime="text/plain",
    )


def _set_sample_text(sample_text: str) -> None:
    """Populate the text area via button callback before widget instantiation."""
    st.session_state["text_input"] = sample_text


def _clear_inputs() -> None:
    """Clear text area and last result via button callback before widget instantiation."""
    st.session_state["text_input"] = ""
    st.session_state["last_result"] = None
    st.session_state["last_db_status"] = None


def render_detector_tab(
    db: DatabaseManager | None, model_choice: str, threshold: float
) -> None:
    """Render Module 13.1 User Input & detection execution flow."""
    st.info(PROBABILISTIC_DISCLAIMER)

    btn_col1, btn_col2, btn_col3 = st.columns([1, 1, 3])
    with btn_col1:
        st.button(
            "Load Sample Human Text",
            on_click=_set_sample_text,
            args=(SAMPLE_HUMAN_TEXT,),
            use_container_width=True,
        )
    with btn_col2:
        st.button(
            "Load Sample AI Text",
            on_click=_set_sample_text,
            args=(SAMPLE_AI_TEXT,),
            use_container_width=True,
        )

    text = st.text_area(
        f"Enter or paste English text ({MIN_WORD_COUNT} to {MAX_WORD_COUNT} words):",
        key="text_input",
        height=230,
        placeholder="Paste an essay, paragraph, or article here to analyse...",
    )

    action_col1, action_col2, _ = st.columns([1, 1, 4])
    analyse_clicked = action_col1.button("Analyse", type="primary", use_container_width=True)
    action_col2.button("Clear", on_click=_clear_inputs, use_container_width=True)

    if analyse_clicked:
        try:
            if model_choice.startswith("Pretrained RoBERTa"):
                detector = get_transformer_detector()
                model_label = f"RoBERTa ({PRIMARY_MODEL_NAME})"
            else:
                detector = get_baseline_detector()
                model_label = "Baseline (TF-IDF + Logistic Regression)"
        except ModelLoadError as exc:
            st.error(f"Model loading error: {exc}")
            return

        with st.spinner("Running validation, NLP preprocessing, and model inference..."):
            validation, output = run_detection_pipeline(
                raw_text=text,
                detector=detector,
                model_used=model_label,
                min_words=MIN_WORD_COUNT,
                max_words=MAX_WORD_COUNT,
                threshold=threshold,
            )

        if not validation.is_valid or output is None:
            st.warning(validation.error_message)
            st.session_state["last_result"] = None
            st.session_state["last_db_status"] = None
            return

        db_status: tuple[str, str] | None = None
        user = st.session_state.get("user")
        if user and db is not None:
            try:
                db.save_analysis(
                    user_id=user["user_id"],
                    input_text=output.cleaned_text,
                    word_count=output.word_count,
                    predicted_result=output.classification.predicted_label,
                    ai_probability=output.classification.ai_probability,
                    human_probability=output.classification.human_probability,
                    confidence_score=output.confidence.confidence_score,
                )
                db_status = ("success", "Saved to your detection history.")
            except DatabaseError as exc:
                # Table 9.2: Result is still displayed; user is informed record wasn't saved
                db_status = (
                    "warning",
                    f"Result generated, but could not save to history ({exc}).",
                )

        st.session_state["last_result"] = output
        st.session_state["last_db_status"] = db_status

    if st.session_state.get("last_result") is not None:
        st.divider()
        render_result(
            st.session_state["last_result"],
            st.session_state.get("last_db_status"),
        )


def render_history_tab(db: DatabaseManager | None) -> None:
    """Render Module 13.10 saved history view for logged-in users."""
    user = st.session_state.get("user")
    if not user:
        st.info(
            "Log in or register from the sidebar to save and view your detection history. "
            "Guest analyses are never stored."
        )
        return

    if db is None:
        st.error("Database is unavailable.")
        return

    try:
        records = db.get_user_history(user["user_id"])
    except DatabaseError as exc:
        st.error(str(exc))
        return

    if not records:
        st.info("No saved analyses yet. Run an analysis while logged in to see it here.")
        return

    st.write(f"Showing **{len(records)}** saved record(s) for **{user['username']}**:")
    for rec in records:
        preview = rec["input_text"][:120].replace("\n", " ")
        if len(rec["input_text"]) > 120:
            preview += "..."
        header = (
            f"{rec['analysis_timestamp']} | {rec['predicted_result']} | "
            f"{rec['word_count']} words | Confidence: {rec['confidence_score'] * 100:.1f}%"
        )
        with st.expander(header):
            st.write(f"**AI Probability:** {rec['ai_probability'] * 100:.2f}%")
            st.write(f"**Human Probability:** {rec['human_probability'] * 100:.2f}%")
            st.write(f"**Text Preview:** {preview}")
            if st.button(
                "Delete Record",
                key=f"del_{rec['history_id']}",
                type="secondary",
            ):
                try:
                    if db.delete_history_record(user["user_id"], rec["history_id"]):
                        st.success("Record deleted.")
                        st.rerun()
                except DatabaseError as exc:
                    st.error(str(exc))


def render_about_tab() -> None:
    """Display system architecture, model details, and academic context."""
    st.markdown(
        """
        ### Project Overview
        **AI vs Human Text Detector** is a web-based NLP and text-classification application
        that estimates whether an English passage is more likely **AI-generated** or
        **human-written**, or **Uncertain** when class probabilities are close.

        ### 10-Stage Processing Pipeline
        1. **User Input**: Text entry via Streamlit interface.
        2. **Input Validation**: Checks non-empty text, real words, English language, and 50–2000 word limits.
        3. **Text Preprocessing**: Removes extra whitespace/control chars while preserving punctuation and capitalization.
        4. **Tokenization**: Sub-word chunking (max 512 tokens) for RoBERTa + NLTK sentence/word tokenization.
        5. **Feature Extraction**: Word count, sentence count, average sentence length, variation, and vocabulary richness.
        6. **Model Processing**: Pretrained RoBERTa (`roberta-base-openai-detector`) or TF-IDF + Logistic Regression baseline.
        7. **Classification**: Softmax probabilities averaged across chunks, with `Uncertain` threshold (default `0.60`).
        8. **Confidence Calculation**: Higher class probability presented as model confidence with calibration warning.
        9. **Result Generation**: Combines scores, summary, and optional SQLite persistence (`USER`, `TEXT_ANALYSIS`, `DETECTION_HISTORY`).
        10. **Output**: Interactive probability bars, linguistic summary, and plain-text `.txt` report download.

        ### Key Limitations
        - **False Positives**: Formal, structured, or non-native English human writing can occasionally be flagged as AI.
        - **False Negatives**: Paraphrased AI text or outputs from newer LLMs can appear human-written.
        - **Not a Plagiarism Checker**: Analyses internal writing style patterns rather than matching external documents.
        """
    )


def main() -> None:
    init_session_state()

    try:
        db: DatabaseManager | None = get_db_manager()
    except DatabaseError:
        db = None

    st.title("AI vs Human Text Detector")
    st.caption(
        "MCA Project (KCA 353) — Probabilistic NLP Text Classification using RoBERTa & Scikit-learn"
    )

    model_choice, threshold = render_sidebar(db)

    tab_detect, tab_history, tab_about = st.tabs(
        ["Detector", "Detection History", "Architecture & Limitations"]
    )

    with tab_detect:
        render_detector_tab(db, model_choice, threshold)

    with tab_history:
        render_history_tab(db)

    with tab_about:
        render_about_tab()


if __name__ == "__main__":
    main()
