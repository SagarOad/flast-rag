"""
app.py – DMS Vector Search + RAG microservice.

Endpoints:
  GET  /health
  POST /ingest          { documentId, text }
  POST /search          { query, documentIds?, topK? }
  POST /rag             { query, documentIds?, topK? }
  DELETE /documents/:id
"""
import logging
from flask import Flask, request, jsonify
from flask_cors import CORS

import config
import vector_store
import rag as rag_module

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)


# ── Helpers ───────────────────────────────────────────────────────────────

def _err(msg: str, status: int):
    return jsonify({"error": msg}), status


# ── Health ────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    if vector_store.chroma_is_healthy():
        return jsonify({"status": "ok", "chroma": "connected"}), 200
    return jsonify({"status": "error", "chroma": "disconnected"}), 503


# ── Ingest ────────────────────────────────────────────────────────────────

@app.post("/ingest")
def ingest():
    """
    Called by .NET after it extracts text from a document.
    Body: { "documentId": 42, "text": "full plain text of the document..." }
    """
    body = request.get_json(silent=True) or {}

    document_id = body.get("documentId")
    text        = body.get("text", "")

    if document_id is None:
        return _err("'documentId' is required.", 400)
    if not isinstance(document_id, int):
        return _err("'documentId' must be an integer.", 400)
    if not text or not text.strip():
        return _err("'text' must be a non-empty string.", 400)

    try:
        chunks_stored = vector_store.ingest_document(document_id, text)
    except Exception as e:
        logger.exception("Ingest failed for documentId=%s", document_id)
        return _err(f"Ingest failed: {e}", 500)

    return jsonify({
        "ok":           True,
        "documentId":   document_id,
        "chunksStored": chunks_stored,
    }), 200


# ── Search ────────────────────────────────────────────────────────────────

@app.post("/search")
def search():
    """
    Pure vector similarity search — no LLM involved.
    Body: { "query": "...", "documentIds": [1, 2], "topK": 5 }
    documentIds is optional — omit to search all documents.
    """
    body = request.get_json(silent=True) or {}

    query = body.get("query", "").strip()
    if not query:
        return _err("'query' must be a non-empty string.", 400)

    document_ids = body.get("documentIds")
    top_k        = body.get("topK", config.DEFAULT_TOP_K)

    if not isinstance(top_k, int) or top_k < 1:
        return _err("'topK' must be a positive integer.", 400)
    if document_ids is not None:
        if not isinstance(document_ids, list) or not all(isinstance(d, int) for d in document_ids):
            return _err("'documentIds' must be a list of integers or null.", 400)

    try:
        results = vector_store.search(
            query=query,
            top_k=top_k,
            document_ids=document_ids or None,
        )
    except Exception as e:
        logger.exception("Search failed")
        return _err(f"Search failed: {e}", 500)

    return jsonify({"results": results}), 200


# ── RAG ───────────────────────────────────────────────────────────────────

@app.post("/rag")
def rag():
    """
    Search + LLM answer.
    Body: { "query": "...", "documentIds": [1, 2], "topK": 5 }
    Requires LLM_BASE_URL and LLM_MODEL to be set in .env.
    Works with Ollama, LM Studio, OpenAI, or Gemini (OpenAI-compat).
    """
    body = request.get_json(silent=True) or {}

    query = body.get("query", "").strip()
    if not query:
        return _err("'query' must be a non-empty string.", 400)

    document_ids = body.get("documentIds")
    top_k        = body.get("topK", config.DEFAULT_TOP_K)

    if not isinstance(top_k, int) or top_k < 1:
        return _err("'topK' must be a positive integer.", 400)
    if document_ids is not None:
        if not isinstance(document_ids, list) or not all(isinstance(d, int) for d in document_ids):
            return _err("'documentIds' must be a list of integers or null.", 400)

    try:
        result = rag_module.rag_query(
            query=query,
            top_k=top_k,
            document_ids=document_ids or None,
        )
    except Exception as e:
        logger.exception("RAG failed")
        return _err(f"RAG failed: {e}", 500)

    return jsonify(result), 200


# ── Delete ────────────────────────────────────────────────────────────────

@app.delete("/documents/<int:document_id>")
def delete_document(document_id: int):
    """
    Remove all vectors for a document.
    Called by .NET when a document is deleted from the DMS.
    """
    try:
        ok = vector_store.delete_document(document_id)
    except Exception as e:
        logger.exception("Delete failed for documentId=%d", document_id)
        return _err(f"Delete failed: {e}", 500)

    if ok:
        return jsonify({"ok": True, "documentId": document_id}), 200
    return _err("Delete failed.", 500)


# ── Entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    logger.info("Starting on %s:%s", config.FLASK_HOST, config.FLASK_PORT)
    app.run(host=config.FLASK_HOST, port=config.FLASK_PORT, debug=False)

# ── Debug / Inspection endpoints (development only) ───────────────────────

@app.get("/debug/chunks")
def debug_all_chunks():
    """
    Returns all chunks stored in ChromaDB.
    Optional query param: ?documentId=1 to filter by a specific document.
    Example: GET /debug/chunks
             GET /debug/chunks?documentId=2
    """
    try:
        collection = vector_store._get_collection()
        doc_id_param = request.args.get("documentId")

        if doc_id_param is not None:
            try:
                doc_id_filter = int(doc_id_param)
            except ValueError:
                return _err("documentId query param must be an integer.", 400)
            result = collection.get(
                where={"document_id": doc_id_filter},
                include=["documents", "metadatas"]
            )
        else:
            result = collection.get(include=["documents", "metadatas"])

        chunks = []
        for doc, meta in zip(result["documents"], result["metadatas"]):
            chunks.append({
                "documentId":  meta.get("document_id"),
                "chunkIndex":  meta.get("chunk_index"),
                "chunkText":   doc,
                "charCount":   len(doc),
            })

        # Sort by documentId then chunkIndex for readability
        chunks.sort(key=lambda x: (x["documentId"], x["chunkIndex"]))

        return jsonify({
            "totalChunks": len(chunks),
            "chunks": chunks,
        }), 200

    except Exception as e:
        logger.exception("debug/chunks failed")
        return _err(f"Failed: {e}", 500)


@app.get("/debug/stats")
def debug_stats():
    """
    Returns a summary: how many chunks per document.
    Example: GET /debug/stats
    """
    try:
        collection = vector_store._get_collection()
        result = collection.get(include=["metadatas"])

        stats = {}
        for meta in result["metadatas"]:
            did = meta.get("document_id", "unknown")
            stats[did] = stats.get(did, 0) + 1

        summary = [
            {"documentId": did, "chunkCount": count}
            for did, count in sorted(stats.items())
        ]

        return jsonify({
            "totalChunks":     sum(stats.values()),
            "totalDocuments":  len(stats),
            "documents":       summary,
        }), 200

    except Exception as e:
        logger.exception("debug/stats failed")
        return _err(f"Failed: {e}", 500)