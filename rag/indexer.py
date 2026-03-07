"""
RAG Indexer — builds FAISS index from knowledge base documents.

Loads Markdown files, chunks by section, embeds with OpenAI,
and stores in a FAISS flat index with metadata sidecar.
"""

import os
import json
import numpy as np
import faiss
from openai import OpenAI
from config import (
    OPENAI_API_KEY, EMBEDDING_MODEL, EMBEDDING_DIM,
    KNOWLEDGE_BASE_DIR, FAISS_INDEX_DIR, CHUNK_SIZE, CHUNK_OVERLAP,
)


client = OpenAI(api_key=OPENAI_API_KEY)


def load_documents(directory: str) -> list[dict]:
    """Load all .md files from the knowledge base directory."""
    docs = []
    for filename in sorted(os.listdir(directory)):
        if not filename.endswith(".md"):
            continue
        filepath = os.path.join(directory, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
        docs.append({"filename": filename, "content": content})
    return docs


def chunk_document(doc: dict, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """
    Split a document into chunks by section headings.
    Falls back to character-based splitting if sections are too large.
    """
    content = doc["content"]
    filename = doc["filename"]
    chunks = []

    # Split by markdown headings
    sections = []
    current_section = ""
    current_heading = filename

    for line in content.split("\n"):
        if line.startswith("# ") or line.startswith("## ") or line.startswith("### "):
            if current_section.strip():
                sections.append({
                    "heading": current_heading,
                    "text": current_section.strip()
                })
            current_heading = line.lstrip("#").strip()
            current_section = line + "\n"
        else:
            current_section += line + "\n"

    if current_section.strip():
        sections.append({
            "heading": current_heading,
            "text": current_section.strip()
        })

    # Further split large sections by character count (approximate tokens ≈ chars/4)
    max_chars = chunk_size * 4
    overlap_chars = overlap * 4

    for section in sections:
        text = section["text"]
        if len(text) <= max_chars:
            chunks.append({
                "text": text,
                "source": filename,
                "heading": section["heading"],
            })
        else:
            # Character-based splitting with overlap
            start = 0
            while start < len(text):
                end = start + max_chars
                chunk_text = text[start:end]
                chunks.append({
                    "text": chunk_text,
                    "source": filename,
                    "heading": section["heading"],
                })
                start = end - overlap_chars

    return chunks


def embed_texts(texts: list[str], batch_size: int = 50) -> np.ndarray:
    """Embed a list of texts using OpenAI embeddings API."""
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch,
        )
        batch_embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embeddings)
    return np.array(all_embeddings, dtype="float32")


def build_index():
    """Build FAISS index from all knowledge base documents."""
    print("Loading documents...")
    docs = load_documents(KNOWLEDGE_BASE_DIR)
    print(f"  Loaded {len(docs)} documents")

    print("Chunking documents...")
    all_chunks = []
    for doc in docs:
        chunks = chunk_document(doc)
        all_chunks.extend(chunks)
    print(f"  Created {len(all_chunks)} chunks")

    print("Embedding chunks...")
    texts = [c["text"] for c in all_chunks]
    embeddings = embed_texts(texts)
    print(f"  Embedded {len(embeddings)} chunks (dim={embeddings.shape[1]})")

    # Build FAISS index
    print("Building FAISS index...")
    index = faiss.IndexFlatIP(EMBEDDING_DIM)  # Inner product (cosine after normalization)
    # Normalize embeddings for cosine similarity
    faiss.normalize_L2(embeddings)
    index.add(embeddings)

    # Save index and metadata
    os.makedirs(FAISS_INDEX_DIR, exist_ok=True)
    faiss.write_index(index, os.path.join(FAISS_INDEX_DIR, "index.faiss"))

    metadata = []
    for chunk in all_chunks:
        metadata.append({
            "text": chunk["text"],
            "source": chunk["source"],
            "heading": chunk["heading"],
        })
    with open(os.path.join(FAISS_INDEX_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Index saved to {FAISS_INDEX_DIR}/ ({index.ntotal} vectors)")
    return index, metadata


if __name__ == "__main__":
    build_index()
