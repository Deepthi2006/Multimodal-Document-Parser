# pinecone_client.py
"""
Pinecone-based RAG helper.

- Embeds text with a local SentenceTransformer model (free).
- Stores chunks in Pinecone with metadata (username, doc_id, etc.).
- Queries Pinecone for RAG at chat time.
"""

import os
from typing import List

from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

# -----------------------------
# Global config
# -----------------------------
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "my-model-index")
PINECONE_NAMESPACE_PREFIX = os.getenv("PINECONE_NAMESPACE_PREFIX", "doc-ns")

if not PINECONE_API_KEY:
    raise RuntimeError("PINECONE_API_KEY is not set in environment variables.")

_pc = Pinecone(api_key=PINECONE_API_KEY)
_index = _pc.Index(PINECONE_INDEX_NAME)

# Local free embedding model (384-dim)
_embed_model = SentenceTransformer("all-MiniLM-L6-v2")


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Return list of embedding vectors for given texts."""
    if not texts:
        return []
    # convert numpy to plain Python lists
    return _embed_model.encode(texts, show_progress_bar=False).tolist()


def chunk_text(text: str, max_chars: int = 1000, overlap: int = 100) -> List[str]:
    """Simple character-based chunking with overlap."""
    text = (text or "").strip()
    if not text:
        return []

    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + max_chars)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap
        if start < 0:
            start = 0
        if start >= n:
            break
    return chunks


def upsert_doc_chunks(
    username: str,
    doc_id: str,
    filename: str,
    combined_text: str,
) -> None:
    """
    Chunk full document text (summary + body + OCR + vision)
    and upsert into Pinecone with metadata.
    """
    ns = f"{PINECONE_NAMESPACE_PREFIX}-{username}"
    chunks = chunk_text(combined_text)
    if not chunks:
        return

    vectors = []
    embeddings = embed_texts(chunks)

    for i, (chunk, vec) in enumerate(zip(chunks, embeddings)):
        vid = f"{doc_id}-chunk-{i}"
        metadata = {
            "username": username,
            "doc_id": doc_id,
            "filename": filename,
            "chunk_index": i,
            "text": chunk,
        }
        # new pinecone client: list of (id, vector, metadata)
        vectors.append((vid, vec, metadata))

    if vectors:
        _index.upsert(vectors=vectors, namespace=ns)


def query_doc_chunks(
    username: str,
    doc_id: str,
    query: str,
    top_k: int = 5,
) -> List[str]:
    """Query Pinecone and return top-k chunk texts."""
    ns = f"{PINECONE_NAMESPACE_PREFIX}-{username}"
    query = (query or "").strip()
    if not query:
        return []

    q_vec = embed_texts([query])[0]
    res = _index.query(
        vector=q_vec,
        top_k=top_k,
        namespace=ns,
        include_metadata=True,
    )

    out_chunks = []
    for match in res.matches or []:
        meta = match.metadata or {}
        if meta.get("doc_id") == doc_id and "text" in meta:
            out_chunks.append(meta["text"])
    return out_chunks
