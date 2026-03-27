import os
from dotenv import load_dotenv

load_dotenv()

# ChromaDB
CHROMA_PERSIST_PATH   = os.getenv("CHROMA_PERSIST_PATH",   "./chroma_data")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "document_chunks")

# Embedding model
# all-MiniLM-L6-v2      → English only,  384-dim, fast (~90MB)
# paraphrase-multilingual-MiniLM-L12-v2 → Arabic + English, 512-dim (~400MB)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# Chunking
CHUNK_SIZE    = int(os.getenv("CHUNK_SIZE",    "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# LLM  (any OpenAI-compatible endpoint — Ollama, LM Studio, OpenAI, Gemini-compat)
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434")
LLM_MODEL    = os.getenv("LLM_MODEL",    "llama2")

# Flask
FLASK_HOST = os.getenv("FLASK_HOST", "0.0.0.0")
FLASK_PORT = int(os.getenv("FLASK_PORT", "5000"))

# Search
DEFAULT_TOP_K = 10
