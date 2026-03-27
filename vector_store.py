"""
vector_store.py – ChromaDB client, embedding, ingest & search.
"""
from typing import List, Optional, Dict, Any
import logging

import chromadb
from sentence_transformers import SentenceTransformer

import config
from chunking import chunk_text

logger = logging.getLogger(__name__)

_chroma_client = None
_collection    = None
_embedding_model: Optional[SentenceTransformer] = None


# ── Singletons ────────────────────────────────────────────────────────────

def _get_client():
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=config.CHROMA_PERSIST_PATH)
    return _chroma_client


def _get_collection():
    global _collection
    if _collection is None:
        _collection = _get_client().get_or_create_collection(
            name=config.CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def _get_model() -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        logger.info("Loading embedding model: %s", config.EMBEDDING_MODEL)
        _embedding_model = SentenceTransformer(config.EMBEDDING_MODEL)
    return _embedding_model


def embed(texts: List[str]) -> List[List[float]]:
    return _get_model().encode(texts, show_progress_bar=False).tolist()


# ── Health ────────────────────────────────────────────────────────────────

def chroma_is_healthy() -> bool:
    try:
        _get_collection().count()
        return True
    except Exception:
        return False


# ── Ingest ────────────────────────────────────────────────────────────────

def ingest_document(document_id: int, text: str) -> int:
    """
    Chunk text, embed each chunk, replace any existing chunks for
    this document_id, and store in ChromaDB.
    Returns number of chunks stored.
    """
    collection = _get_collection()

    # Delete stale chunks for this document (upsert strategy)
    try:
        collection.delete(where={"document_id": document_id})
    except Exception as e:
        logger.debug("Pre-ingest delete (may be empty): %s", e)

    chunks = chunk_text(text)
    if not chunks:
        return 0

    embeddings = embed(chunks)
    ids        = [f"doc_{document_id}_chunk_{i}" for i in range(len(chunks))]
    metadatas  = [{"document_id": document_id, "chunk_index": i} for i in range(len(chunks))]

    collection.upsert(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
    logger.info("Stored %d chunks for documentId=%d", len(chunks), document_id)
    return len(chunks)


# ── Search ────────────────────────────────────────────────────────────────

def search(
    query: str,
    top_k: int = config.DEFAULT_TOP_K,
    document_ids: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    """
    Embed query, find top-k similar chunks.
    Optionally filter by document_ids.
    Returns list of {documentId, chunkText, score}.
    """
    collection = _get_collection()
    total = collection.count()
    if total == 0:
        return []

    query_vec = embed([query])[0]

    where = None
    if document_ids:
        where = (
            {"document_id": document_ids[0]}
            if len(document_ids) == 1
            else {"document_id": {"$in": document_ids}}
        )

    kwargs: Dict[str, Any] = {
        "query_embeddings": [query_vec],
        "n_results":        min(top_k, total),
        "include":          ["documents", "metadatas", "distances"],
    }
    if where:
        kwargs["where"] = where

    res = collection.query(**kwargs)

    output = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        output.append({
            "documentId": int(meta.get("document_id", -1)),
            "chunkText":  doc,
            "score":      round(1.0 - float(dist), 6),   # cosine similarity
        })

    output.sort(key=lambda x: x["score"], reverse=True)
    return output


# ── Delete ────────────────────────────────────────────────────────────────

def delete_document(document_id: int) -> bool:
    try:
        _get_collection().delete(where={"document_id": document_id})
        return True
    except Exception as e:
        logger.error("Delete failed for documentId=%d: %s", document_id, e)
        return False
