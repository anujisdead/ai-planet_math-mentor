"""Central configuration for Math Mentor application."""

import os
from dotenv import load_dotenv

load_dotenv()

# ── OpenAI ──────────────────────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# Fallback for Streamlit Community Cloud
if not OPENAI_API_KEY:
    try:
        import streamlit as st
        OPENAI_API_KEY = st.secrets.get("OPENAI_API_KEY", "")
    except Exception:
        pass

LLM_MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536

# ── RAG ─────────────────────────────────────────────────────────────────
KNOWLEDGE_BASE_DIR = os.path.join(os.path.dirname(__file__), "knowledge_base")
FAISS_INDEX_DIR = os.path.join(os.path.dirname(__file__), "faiss_index")
CHUNK_SIZE = 500          # tokens per chunk
CHUNK_OVERLAP = 50        # overlap tokens
RETRIEVAL_TOP_K = 5

# ── Confidence thresholds ───────────────────────────────────────────────
OCR_CONFIDENCE_THRESHOLD = 60.0     # percent
ASR_CONFIDENCE_THRESHOLD = 0.5      # whisper avg log-prob
VERIFIER_CONFIDENCE_THRESHOLD = 0.7  # 0-1 scale

# ── Memory ──────────────────────────────────────────────────────────────
MEMORY_DB_PATH = os.path.join(os.path.dirname(__file__), "memory.db")
MEMORY_SIMILAR_TOP_K = 3

# ── Whisper ─────────────────────────────────────────────────────────────
WHISPER_MODEL = "base"
