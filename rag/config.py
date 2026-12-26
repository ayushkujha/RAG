"""Central configuration and defaults for the local RAG engine."""

from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
SQLITE_DB_PATH = DATA_DIR / "docuchat.db"
CHROMA_DB_PATH = BASE_DIR / "chroma_db"

SUPPORTED_EXTENSIONS = ("pdf", "docx", "xlsx", "xls", "csv", "txt", "md")
MAX_UPLOAD_MB = 100

DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"

DEFAULT_SETTINGS: dict[str, str | int | float | bool] = {
    "chunk_size": 600,
    "chunk_overlap": 120,
    "top_k": 5,
    "hybrid_alpha": 0.60,  # 0.0 = pure BM25 keyword, 1.0 = pure dense vector
    "min_relevance": 0.05,
    "use_mmr": True,
    "ollama_host": DEFAULT_OLLAMA_HOST,
    "ollama_model": "auto",
    "embedding_mode": "auto",  # auto | onnx_minilm | ollama | offline_lexical
    "embedding_model": "all-MiniLM-L6-v2",
    "generation_mode": "extractive",  # extractive (instant, zero Ollama) | ollama (optional) | auto
    "temperature": 0.15,
    "max_output_tokens": 512,
    "deep_think": False,
    "theme": "light",
}

QUICK_ACTIONS: list[dict[str, str]] = [
    {
        "id": "ask",
        "label": "Ask",
        "icon": ":material/chat_bubble:",
        "prompt": "What are the main topics covered in these documents?",
    },
    {
        "id": "summarize",
        "label": "Summarize",
        "icon": ":material/description:",
        "prompt": "Summarize the key ideas and conclusions from the attached documents.",
    },
    {
        "id": "explain",
        "label": "Explain",
        "icon": ":material/lightbulb:",
        "prompt": "Explain the core concepts from these documents in simple, clear terms.",
    },
    {
        "id": "compare",
        "label": "Compare",
        "icon": ":material/compare_arrows:",
        "prompt": "Compare the main sections, methods, or documents and highlight key differences.",
    },
    {
        "id": "extract",
        "label": "Extract",
        "icon": ":material/table_chart:",
        "prompt": "Extract the most important facts, definitions, formulas, dates, and numbers.",
    },
]

DEFAULT_SUGGESTIONS: list[str] = [
    "Summarize this document",
    "List the key points",
    "Compare the data",
    "Extract important details",
]
