"""
🧮 Math Mentor — Multimodal AI Math Tutor
==========================================
Main Streamlit application.

Supports text, image (OCR), and audio (ASR) input for solving
JEE-style math problems with RAG, multi-agent pipeline, HITL, and memory.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import streamlit as st
import json
import time

from config import OCR_CONFIDENCE_THRESHOLD, ASR_CONFIDENCE_THRESHOLD
from input_processing.ocr import extract_text_from_image
from input_processing.asr import transcribe_audio
from input_processing.text_input import clean_text_input
from agents.orchestrator import run_pipeline, PipelineResult
from hitl.manager import HITLManager, HITLAction, HITLResponse
from memory.store import MemoryStore

# ── Page Configuration ─────────────────────────────────────────────────
st.set_page_config(
    page_title="Math Mentor — AI Math Tutor",
    page_icon="🧮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .main-header h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
    }
    .main-header p {
        margin: 0.3rem 0 0 0;
        opacity: 0.9;
        font-size: 0.95rem;
    }

    /* Confidence badges */
    .confidence-high {
        background: linear-gradient(135deg, #10b981, #059669);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        display: inline-block;
    }
    .confidence-medium {
        background: linear-gradient(135deg, #f59e0b, #d97706);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        display: inline-block;
    }
    .confidence-low {
        background: linear-gradient(135deg, #ef4444, #dc2626);
        color: white;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        display: inline-block;
    }

    /* Agent trace cards */
    .agent-card {
        background: #f8f9fc;
        border-left: 4px solid #667eea;
        padding: 12px 16px;
        border-radius: 0 8px 8px 0;
        margin-bottom: 8px;
    }
    .agent-card-title {
        font-weight: 600;
        color: #374151;
        margin-bottom: 4px;
    }
    .agent-card-time {
        font-size: 0.8rem;
        color: #9ca3af;
    }

    /* Source card */
    .source-card {
        background: #f0f9ff;
        border: 1px solid #bae6fd;
        padding: 10px 14px;
        border-radius: 8px;
        margin-bottom: 8px;
        font-size: 0.9rem;
    }
    .source-label {
        font-weight: 600;
        color: #0369a1;
        font-size: 0.8rem;
        margin-bottom: 4px;
    }

    /* HITL banner */
    .hitl-banner {
        background: linear-gradient(135deg, #fef3c7, #fde68a);
        border: 2px solid #f59e0b;
        padding: 16px;
        border-radius: 12px;
        margin: 12px 0;
    }

    /* Memory indicator */
    .memory-badge {
        background: #ede9fe;
        color: #7c3aed;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 500;
    }

    /* Sidebar */
    .sidebar-stats {
        background: #f3f4f6;
        padding: 12px;
        border-radius: 10px;
        margin-top: 8px;
    }

    div[data-testid="stExpander"] {
        border: 1px solid #e5e7eb;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


# ── Initialize Session State ──────────────────────────────────────────
def init_session():
    """Initialize Streamlit session state variables."""
    defaults = {
        "memory_store": MemoryStore(),
        "hitl_manager": HITLManager(),
        "pipeline_result": None,
        "extracted_text": "",
        "extraction_confidence": 100.0,
        "input_processed": False,
        "hitl_active": False,
        "hitl_stage": "",
        "last_problem_id": None,
        "solving_in_progress": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_session()


# ── Sidebar ────────────────────────────────────────────────────────────
def render_sidebar():
    """Render the sidebar with input mode selector, stats, and info."""
    with st.sidebar:
        st.markdown("### 🧮 Math Mentor")
        st.markdown("*Your AI-powered JEE math tutor*")
        st.divider()

        # Input mode
        input_mode = st.radio(
            "📥 Input Mode",
            ["✏️ Text", "📷 Image (OCR)", "🎤 Audio (ASR)"],
            index=0,
            key="input_mode_selector",
            help="Choose how to input your math problem"
        )

        st.divider()

        # Memory stats
        st.markdown("### 📊 Memory Stats")
        stats = st.session_state.memory_store.get_stats()
        col1, col2 = st.columns(2)
        col1.metric("Problems Solved", stats["total_problems"])
        col2.metric("Corrections", stats["total_corrections"])
        col1.metric("✅ Correct", stats["correct_feedback"])
        col2.metric("❌ Incorrect", stats["incorrect_feedback"])

        st.divider()

        # Recent problems
        recent = st.session_state.memory_store.get_recent_problems(5)
        if recent:
            st.markdown("### 📝 Recent Problems")
            for prob in recent:
                feedback_icon = "✅" if prob.get("user_feedback") == "correct" else \
                               "❌" if prob.get("user_feedback") == "incorrect" else "⏳"
                q = prob.get("parsed_question", "")[:50]
                st.caption(f"{feedback_icon} {q}...")

        st.divider()
        st.markdown(
            "<div style='font-size:0.75rem;color:#9ca3af;text-align:center;'>"
            "Built with ❤️ using Streamlit + OpenAI<br>"
            "RAG · Multi-Agent · HITL · Memory"
            "</div>",
            unsafe_allow_html=True
        )

        return input_mode

input_mode = render_sidebar()


# ── Main Header ────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🧮 Math Mentor</h1>
    <p>Upload a photo, speak a question, or type a math problem — I'll solve it step by step!</p>
</div>
""", unsafe_allow_html=True)


# ── Input Processing ───────────────────────────────────────────────────
def handle_text_input():
    """Handle text mode input."""
    text = st.text_area(
        "Type your math problem:",
        height=120,
        placeholder="e.g., Solve x² - 5x + 6 = 0\n\nor\n\nFind the probability of getting exactly 3 heads in 5 coin tosses",
        key="txt_in_new",
    )
    return text


def handle_image_input():
    """Handle image mode input with OCR."""
    uploaded_file = st.file_uploader(
        "Upload an image of a math problem (JPG/PNG):",
        type=["jpg", "jpeg", "png"],
        key="img_in_new",
    )
    if uploaded_file is not None:
        col1, col2 = st.columns([1, 1])
        with col1:
            st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)

        with col2:
            with st.spinner("🔍 Reading image with AI Vision..."):
                image_bytes = uploaded_file.read()
                ocr_result = extract_text_from_image(image_bytes)

            if "error" in ocr_result:
                st.error(f"OCR Error: {ocr_result['error']}")
                return None

            st.session_state.extracted_text = ocr_result["text"]
            st.session_state.extraction_confidence = ocr_result["confidence"]

            # Method badge
            method = ocr_result.get("method", "unknown")
            method_label = "🤖 OpenAI Vision" if method == "openai_vision" else "📝 Tesseract OCR"
            st.caption(f"Extraction method: {method_label}")

            # Confidence indicator
            conf = ocr_result["confidence"]
            if conf >= 80:
                st.markdown(f'<span class="confidence-high">Confidence: {conf:.0f}%</span>', unsafe_allow_html=True)
            elif conf >= 50:
                st.markdown(f'<span class="confidence-medium">Confidence: {conf:.0f}%</span>', unsafe_allow_html=True)
            else:
                st.markdown(f'<span class="confidence-low">Confidence: {conf:.0f}%</span>', unsafe_allow_html=True)

        return ocr_result["text"]
    return None


def handle_audio_input():
    """Handle audio mode input with ASR — record or upload."""

    audio_source = st.radio(
        "Choose audio source:",
        ["🎙️ Record with microphone", "📁 Upload audio file"],
        horizontal=True,
        key="aud_src_new",
    )

    audio_bytes = None
    audio_filename = "recording.wav"

    if "Record" in audio_source:
        recorded = st.audio_input("🎙️ Click to record your math question:", key="mic_in_new")
        if recorded is not None:
            audio_bytes = recorded.read()
            audio_filename = "recording.wav"
    else:
        uploaded_file = st.file_uploader(
            "Upload an audio file of your math question:",
            type=["wav", "mp3", "m4a", "ogg", "flac"],
            key="aud_in_new",
        )
        if uploaded_file is not None:
            st.audio(uploaded_file)
            audio_bytes = uploaded_file.read()
            audio_filename = uploaded_file.name

    if audio_bytes is not None:
        with st.spinner("🎙️ Transcribing audio..."):
            asr_result = transcribe_audio(audio_bytes, audio_filename)

        if "error" in asr_result:
            st.error(f"ASR Error: {asr_result['error']}")
            return None

        st.session_state.extracted_text = asr_result["text"]
        st.session_state.extraction_confidence = asr_result["confidence"] * 100

        # Show confidence
        conf = asr_result["confidence"]
        if conf >= 0.7:
            st.markdown(f'<span class="confidence-high">Transcription Confidence: {conf:.0%}</span>', unsafe_allow_html=True)
        elif conf >= 0.4:
            st.markdown(f'<span class="confidence-medium">Transcription Confidence: {conf:.0%}</span>', unsafe_allow_html=True)
        else:
            st.markdown(f'<span class="confidence-low">Transcription Confidence: {conf:.0%}</span>', unsafe_allow_html=True)

        if asr_result.get("raw_text") and asr_result["raw_text"] != asr_result["text"]:
            with st.expander("🔄 Math notation applied"):
                st.text(f"Original: {asr_result['raw_text']}")
                st.text(f"Processed: {asr_result['text']}")

        return asr_result["text"]
    return None


# ── Input Section ──────────────────────────────────────────────────────
extracted_text = None

if "✏️ Text" in input_mode:
    extracted_text = handle_text_input()
    input_type = "text"
elif "📷 Image" in input_mode:
    extracted_text = handle_image_input()
    input_type = "image"
elif "🎤 Audio" in input_mode:
    extracted_text = handle_audio_input()
    input_type = "audio"


# ── Extraction Preview & HITL (for image/audio) ───────────────────────
if extracted_text and input_type in ("image", "audio"):
    st.markdown("### 📝 Extracted Text Preview")
    st.info("Review and edit the extracted text if needed before solving:")

    # Apply known corrections from memory
    corrected = st.session_state.memory_store.apply_known_corrections(
        extracted_text, source=f"{input_type}_correction"
    )
    if corrected != extracted_text:
        st.caption("🧠 Auto-corrections applied from past feedback")
        extracted_text = corrected

    edited_text = st.text_area(
        "Edit extracted text:",
        value=extracted_text,
        height=100,
        key="edited_extraction",
    )

    # Check for HITL trigger
    conf = st.session_state.extraction_confidence
    threshold = OCR_CONFIDENCE_THRESHOLD if input_type == "image" else ASR_CONFIDENCE_THRESHOLD * 100

    if conf < threshold:
        st.markdown(
            '<div class="hitl-banner">'
            '⚠️ <strong>Human Review Needed</strong> — Extraction confidence is low. '
            'Please review and correct the text above before solving.'
            '</div>',
            unsafe_allow_html=True
        )

    if edited_text != extracted_text:
        # User made corrections — store as learning signal
        st.session_state.memory_store.save_correction(
            original=extracted_text,
            corrected=edited_text,
            source=f"{input_type}_correction",
        )
        st.caption("📝 Your correction has been saved for future learning!")

    extracted_text = edited_text


# ── Solve Button ───────────────────────────────────────────────────────
solve_text = extracted_text
if input_type == "text":
    solve_text = extracted_text

if solve_text and st.button("🚀 Solve Problem", type="primary", use_container_width=True):
    st.session_state.solving_in_progress = True

    with st.spinner("🤔 Thinking... running agent pipeline..."):
        result = run_pipeline(
            raw_text=solve_text,
            input_type=input_type,
            memory_store=st.session_state.memory_store,
        )
        st.session_state.pipeline_result = result
        st.session_state.solving_in_progress = False

    # Save to memory (without feedback initially)
    if result and not result.hitl_needed:
        st.session_state.memory_store.save_problem(
            input_type=input_type,
            raw_input=solve_text,
            parsed_question=result.parsed_problem.get("problem_text", solve_text),
            topic=result.parsed_problem.get("topic", "unknown"),
            retrieved_context=result.rag_context[:500],
            solution=result.solution.get("final_answer", ""),
            explanation=result.explanation.get("explanation", "")[:1000],
            verifier_outcome=json.dumps(result.verification),
            confidence=result.overall_confidence,
        )
        # Get the ID for feedback
        recent = st.session_state.memory_store.get_recent_problems(1)
        if recent:
            st.session_state.last_problem_id = recent[0]["id"]


# ── Results Display ────────────────────────────────────────────────────
result: PipelineResult | None = st.session_state.pipeline_result

if result:
    st.divider()

    # ── HITL Check ──────────────────────────────────────────────────
    if result.hitl_needed and result.hitl_stage == "parser":
        st.markdown(
            '<div class="hitl-banner">'
            '⚠️ <strong>Clarification Needed</strong><br>'
            f'{result.hitl_reason}<br><br>'
            'Please re-phrase your question or provide more details.'
            '</div>',
            unsafe_allow_html=True
        )
        st.stop()

    # ── Layout: Main + Side panel  ──────────────────────────────────
    main_col, side_col = st.columns([2, 1])

    with main_col:
        # ── Final Answer ────────────────────────────────────────────
        st.markdown("### 🎯 Answer")

        # Confidence badge
        conf = result.overall_confidence
        if conf >= 0.8:
            badge = f'<span class="confidence-high">Confidence: {conf:.0%}</span>'
        elif conf >= 0.5:
            badge = f'<span class="confidence-medium">Confidence: {conf:.0%}</span>'
        else:
            badge = f'<span class="confidence-low">Confidence: {conf:.0%}</span>'
        st.markdown(badge, unsafe_allow_html=True)

        # Verifier HITL warning
        if result.hitl_needed and result.hitl_stage == "verifier":
            st.warning(f"⚠️ Verifier flagged for review: {result.hitl_reason}")

        answer = result.solution.get("final_answer", "Could not determine answer")
        st.markdown(f"**{answer}**")

        method = result.solution.get("method_used", "")
        if method:
            st.caption(f"Method: {method}")

        # Show code if used
        code = result.solution.get("code_used", "")
        code_output = result.solution.get("code_output", "")
        if code:
            with st.expander("🐍 Code Used"):
                st.code(code, language="python")
                if code_output:
                    st.text(f"Output: {code_output}")

        st.divider()

        # ── Step-by-step Explanation ────────────────────────────────
        st.markdown("### 📖 Explanation")
        explanation_text = result.explanation.get("explanation", "")
        if explanation_text:
            st.markdown(explanation_text)
        else:
            # Fallback: show solver steps
            steps = result.solution.get("steps", [])
            for step in steps:
                st.markdown(
                    f"**Step {step.get('step_number', '?')}: {step.get('description', '')}**\n\n"
                    f"{step.get('work', '')}"
                )

        # Key concepts and tips
        key_concepts = result.explanation.get("key_concepts", [])
        tips = result.explanation.get("tips", [])
        mistakes = result.explanation.get("common_mistakes", [])

        if key_concepts:
            with st.expander("🔑 Key Concepts"):
                for concept in key_concepts:
                    st.markdown(f"- {concept}")

        if mistakes:
            with st.expander("⚠️ Common Mistakes to Avoid"):
                for mistake in mistakes:
                    st.markdown(f"- {mistake}")

        if tips:
            with st.expander("💡 Tips for Similar Problems"):
                for tip in tips:
                    st.markdown(f"- {tip}")

        st.divider()

        # ── Verification Results ────────────────────────────────────
        st.markdown("### ✅ Verification")
        ver = result.verification
        ver_correct = ver.get("is_correct", False)
        ver_conf = ver.get("confidence", 0)

        col_v1, col_v2 = st.columns(2)
        col_v1.metric("Verified", "✅ Correct" if ver_correct else "⚠️ Issues Found")
        col_v2.metric("Verifier Confidence", f"{ver_conf:.0%}")

        if ver.get("verification_method"):
            st.caption(f"Method: {ver['verification_method']}")

        issues = ver.get("issues", [])
        if issues:
            for issue in issues:
                st.warning(issue)

        edge_cases = ver.get("edge_cases_checked", [])
        if edge_cases:
            with st.expander("🔍 Edge Cases Checked"):
                for ec in edge_cases:
                    st.markdown(f"- {ec}")

        st.divider()

        # ── Feedback ────────────────────────────────────────────────
        st.markdown("### 📣 Feedback")
        st.caption("Help me learn! Was this answer correct?")

        feedback_col1, feedback_col2 = st.columns(2)

        with feedback_col1:
            if st.button("✅ Correct", use_container_width=True, key="fb_correct"):
                if st.session_state.last_problem_id:
                    st.session_state.memory_store.update_feedback(
                        st.session_state.last_problem_id, "correct"
                    )
                    st.success("Thanks! Marked as correct ✅")

        with feedback_col2:
            if st.button("❌ Incorrect", use_container_width=True, key="fb_incorrect"):
                st.session_state.hitl_active = True

        if st.session_state.hitl_active:
            comment = st.text_area(
                "What was wrong? (optional)",
                key="feedback_comment",
                placeholder="e.g., The answer should be x=3, not x=2"
            )
            if st.button("Submit Feedback", key="fb_submit"):
                if st.session_state.last_problem_id:
                    st.session_state.memory_store.update_feedback(
                        st.session_state.last_problem_id, "incorrect", comment
                    )

                    # Save correction for learning
                    if comment:
                        st.session_state.memory_store.save_correction(
                            original=result.solution.get("final_answer", ""),
                            corrected=comment,
                            source="user_feedback",
                            comment=f"Topic: {result.parsed_problem.get('topic', 'unknown')}"
                        )

                    st.error("Marked as incorrect ❌ — I'll learn from this!")
                    st.session_state.hitl_active = False

    # ── Side Panel ──────────────────────────────────────────────────
    with side_col:
        # ── Agent Trace ─────────────────────────────────────────────
        st.markdown("### 🔍 Agent Trace")
        for trace in result.agent_trace:
            with st.expander(f"{'✅' if trace.success else '❌'} {trace.agent_name} ({trace.duration_ms:.0f}ms)"):
                st.caption(f"Input: {trace.input_summary[:100]}...")
                st.json(trace.output)

        st.markdown(f"*Total pipeline time: {result.total_duration_ms:.0f}ms*")

        st.divider()

        # ── Retrieved Context ───────────────────────────────────────
        st.markdown("### 📚 Retrieved Sources")
        if result.rag_results:
            for i, source in enumerate(result.rag_results, 1):
                st.markdown(
                    f'<div class="source-card">'
                    f'<div class="source-label">Source {i}: {source["source"]}</div>'
                    f'{source["heading"]}<br>'
                    f'<small>Score: {source["score"]:.3f}</small>'
                    f'</div>',
                    unsafe_allow_html=True
                )
                with st.expander(f"View full text — Source {i}"):
                    st.markdown(source["text"][:300] + "..." if len(source["text"]) > 300 else source["text"])
        else:
            st.info("No sources retrieved for this query.")

        # ── Similar Past Solutions ──────────────────────────────────
        if result.similar_solutions:
            st.divider()
            st.markdown("### 🧠 Memory — Similar Problems")
            st.markdown(f'<span class="memory-badge">Memory-assisted</span>', unsafe_allow_html=True)
            st.markdown(result.similar_solutions[:500])

        # ── Parsed Problem ──────────────────────────────────────────
        st.divider()
        st.markdown("### 📋 Parsed Problem")
        st.json(result.parsed_problem)

        # ── Routing ─────────────────────────────────────────────────
        st.markdown("### 🗺️ Routing Decision")
        st.json(result.routing)
