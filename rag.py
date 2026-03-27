"""
rag.py – Retrieve relevant chunks then call any OpenAI-compatible LLM.
Works with: Ollama, LM Studio, OpenAI, Gemini (OpenAI-compat mode).
"""
from typing import List, Optional, Dict, Any
import logging

import requests

import config
from vector_store import search

logger = logging.getLogger(__name__)


def _build_prompt(query: str, chunks: List[str]) -> str:
    excerpts = "\n\n".join(
        f"[Excerpt {i+1}]\n{chunk}" for i, chunk in enumerate(chunks)
    )
    return (
        "You are a helpful assistant. Answer the question using ONLY the excerpts "
        "provided below. The excerpts may be in Arabic or English — answer in the "
        "same language as the question. Do not invent information not present in "
        "the excerpts. If the answer is not in the excerpts, say so clearly.\n\n"
        f"Excerpts:\n{excerpts}\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )


def _call_llm(prompt: str) -> str:
    """
    POST to <LLM_BASE_URL>/v1/chat/completions (OpenAI-compatible format).

    Compatible with:
      Ollama      → LLM_BASE_URL=http://localhost:11434
      LM Studio   → LLM_BASE_URL=http://localhost:1234
      OpenAI      → LLM_BASE_URL=https://api.openai.com
      Gemini*     → LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
                    (Gemini supports OpenAI-compatible endpoint)
    """
    url = f"{config.LLM_BASE_URL.rstrip('/')}/v1/chat/completions"
    payload = {
        "model":       config.LLM_MODEL,
        "messages":    [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens":  1024,
        "stream":      False,
    }

    resp = requests.post(url, json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def rag_query(
    query: str,
    top_k: int = config.DEFAULT_TOP_K,
    document_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """
    1. Retrieve top-k relevant chunks from ChromaDB.
    2. Build a grounded prompt.
    3. Call LLM and return answer + deduplicated sources.
    """
    results = search(query=query, top_k=top_k, document_ids=document_ids)

    if not results:
        return {
            "answer":  "No relevant content found in the selected documents.",
            "sources": [],
        }

    chunks = [r["chunkText"] for r in results]
    answer = _call_llm(_build_prompt(query, chunks))

    # Deduplicate sources by documentId
    seen: set = set()
    sources: List[Dict[str, Any]] = []
    for r in results:
        did = r["documentId"]
        if did not in seen:
            seen.add(did)
            sources.append({"documentId": did, "snippet": r["chunkText"][:300]})

    return {"answer": answer, "sources": sources}
