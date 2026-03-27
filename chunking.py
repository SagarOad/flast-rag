"""
chunking.py – Fixed-size character chunking with overlap.
"""
from typing import List
import config


def chunk_text(text: str, chunk_size: int = None, overlap: int = None) -> List[str]:
    """
    Split text into fixed-size character chunks with overlap.
    Returns [] for blank input, single chunk if text fits in chunk_size.
    """
    chunk_size = chunk_size or config.CHUNK_SIZE
    overlap    = overlap if overlap is not None else config.CHUNK_OVERLAP

    if not text or not text.strip():
        return []

    text = text.strip()

    if len(text) <= chunk_size:
        return [text]

    chunks: List[str] = []
    start = 0
    while start < len(text):
        end   = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start += chunk_size - overlap

    return chunks
