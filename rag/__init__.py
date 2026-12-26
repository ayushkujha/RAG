"""DocuChat AI local Retrieval-Augmented Generation (RAG) package."""

from rag.config import (
    DEFAULT_SETTINGS,
    QUICK_ACTIONS,
    SUPPORTED_EXTENSIONS,
    MAX_UPLOAD_MB,
)
from rag.pipeline import RAGPipeline

__all__ = [
    "RAGPipeline",
    "DEFAULT_SETTINGS",
    "QUICK_ACTIONS",
    "SUPPORTED_EXTENSIONS",
    "MAX_UPLOAD_MB",
]
