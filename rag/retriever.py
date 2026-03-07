"""
RAG Retriever — retrieves relevant chunks from the FAISS index.
"""

import os
import json
import numpy as np
import faiss

# Prevent OpenMP thread collision with PyTorch/Whisper
faiss.omp_set_num_threads(1)

from openai import OpenAI
from config import (
    OPENAI_API_KEY, EMBEDDING_MODEL, EMBEDDING_DIM,
    FAISS_INDEX_DIR, RETRIEVAL_TOP_K,
)


client = OpenAI(api_key=OPENAI_API_KEY)

# Module-level cache
_index = None
_metadata = None


def _load_index():
    """Load FAISS index and metadata from disk (cached)."""
    global _index, _metadata
    if _index is not None:
        return _index, _metadata

    index_path = os.path.join(FAISS_INDEX_DIR, "index.faiss")
    meta_path = os.path.join(FAISS_INDEX_DIR, "metadata.json")

    if not os.path.exists(index_path):
        raise FileNotFoundError(
            f"FAISS index not found at {index_path}. "
            "Run `python -m rag.indexer` to build the index first."
        )

    _index = faiss.read_index(index_path)
    with open(meta_path, "r") as f:
        _metadata = json.load(f)

    return _index, _metadata


def embed_query(query: str) -> np.ndarray:
    """Embed a single query string."""
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=[query],
    )
    embedding = np.array([response.data[0].embedding], dtype="float32")
    faiss.normalize_L2(embedding)
    return embedding


def retrieve(query: str, top_k: int = RETRIEVAL_TOP_K) -> list[dict]:
    """
    Retrieve top-k relevant chunks for the given query.

    Returns a list of dicts: {text, source, heading, score}
    Returns empty list if no index or no good matches — never hallucinated citations.
    """
    try:
        index, metadata = _load_index()
    except FileNotFoundError:
        return []

    query_embedding = embed_query(query)
    scores, indices = index.search(query_embedding, min(top_k, index.ntotal))

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        meta = metadata[idx]
        results.append({
            "text": meta["text"],
            "source": meta["source"],
            "heading": meta["heading"],
            "score": float(score),
        })

    return results


def format_context(results: list[dict]) -> str:
    """Format retrieved results into a context string for LLM prompts."""
    if not results:
        return "No relevant reference material found."

    parts = []
    for i, r in enumerate(results, 1):
        parts.append(
            f"[Source {i}: {r['source']} — {r['heading']}]\n{r['text']}"
        )
    return "\n\n---\n\n".join(parts)
