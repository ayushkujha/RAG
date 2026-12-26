"""End-to-end keyless local RAG pipeline facade."""

from __future__ import annotations

import os
import tempfile
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterator

from rag.chunker import chunk_blocks
from rag.config import (
    CHROMA_DB_PATH,
    DEFAULT_OLLAMA_HOST,
    MAX_UPLOAD_MB,
    SQLITE_DB_PATH,
    SUPPORTED_EXTENSIONS,
)
from rag.embeddings import LocalEmbedder
from rag.generator import (
    OllamaStatus,
    detect_ollama,
    stream_ollama_answer,
    synthesize_extractive_answer,
)
from rag.parsers import parse_document
from rag.retriever import HybridRetriever, RetrievedChunk, suggest_questions
from rag.storage import LocalStorage
from rag.vector_store import VectorStore


class RAGPipeline:
    """Orchestrates parsing, chunking, neural embeddings, hybrid retrieval, SQLite persistence, and generation."""

    def __init__(
        self,
        sqlite_path: str | Path = SQLITE_DB_PATH,
        chroma_path: str | Path = CHROMA_DB_PATH,
        embedding_mode: str | None = None,
        allow_download: bool = True,
    ) -> None:
        self.storage = LocalStorage(sqlite_path)
        self.settings = self.storage.get_settings()
        eff_embed_mode = embedding_mode or str(self.settings.get("embedding_mode", "auto"))

        self.embedder = LocalEmbedder(
            mode=eff_embed_mode,
            ollama_host=str(self.settings.get("ollama_host", DEFAULT_OLLAMA_HOST)),
            allow_download=allow_download,
        )
        self.vector_store = VectorStore(
            db_path=chroma_path,
            collection_tag=self.embedder.info.collection_tag,
        )
        self.retriever = HybridRetriever(self.embedder, self.vector_store)
        self._ollama_cache: OllamaStatus | None = None

    def refresh_settings(self) -> dict[str, Any]:
        self.settings = self.storage.get_settings()
        self.embedder.ollama_host = str(self.settings.get("ollama_host", DEFAULT_OLLAMA_HOST))
        return self.settings

    def update_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        self.storage.update_settings(updates)
        self._ollama_cache = None
        return self.refresh_settings()

    def get_ollama_status(self, force_refresh: bool = False) -> OllamaStatus:
        if self._ollama_cache is None or force_refresh:
            host = str(self.settings.get("ollama_host", DEFAULT_OLLAMA_HOST))
            self._ollama_cache = detect_ollama(host=host, timeout=1.5)
        return self._ollama_cache

    def get_active_generation_info(self, force_refresh: bool = False) -> dict[str, Any]:
        mode = str(self.settings.get("generation_mode", "extractive"))
        if mode == "extractive":
            return {
                "backend": "extractive",
                "model": "Built-in Local RAG",
                "label": "Built-in Local RAG",
                "is_llm": False,
                "ollama": self.get_ollama_status(force_refresh=force_refresh),
            }

        ollama = self.get_ollama_status(force_refresh=force_refresh)
        if ollama.available and ollama.models:
            configured = str(self.settings.get("ollama_model", "auto"))
            installed_names = [str(m["name"]) for m in ollama.models]
            chosen = configured if (configured != "auto" and configured in installed_names) else ollama.recommended_model
            if chosen:
                return {
                    "backend": "ollama",
                    "model": chosen,
                    "label": f"Ollama · {chosen}",
                    "is_llm": True,
                    "ollama": ollama,
                }

        return {
            "backend": "extractive",
            "model": "Built-in Local RAG",
            "label": "Built-in Local RAG",
            "is_llm": False,
            "ollama": ollama,
        }

    def get_system_status(self, force_refresh: bool = False) -> dict[str, Any]:
        gen = self.get_active_generation_info(force_refresh=force_refresh)
        emb = self.embedder.info
        docs = self.storage.list_documents()
        chats = self.storage.list_chats()
        return {
            "embedding": asdict(emb),
            "generation": gen,
            "document_count": len(docs),
            "chunk_count": self.vector_store.count(),
            "chat_count": len(chats),
            "collection_name": self.vector_store.collection_name,
        }

    # ---------------- Document Ingestion ----------------

    def ingest_file(self, file_path: str | Path, file_name: str | None = None, chat_id: str | None = None) -> tuple[dict[str, Any], bool]:
        """Parse, chunk, embed, and store a document. Returns (doc_record, was_reused)."""
        path = Path(file_path)
        display_name = file_name or path.name
        ext = os.path.splitext(display_name)[1].lower().lstrip(".")
        if ext and ext not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '.{ext}'. Supported: {', '.join(e.upper() for e in SUPPORTED_EXTENSIONS)}."
            )

        size_bytes = path.stat().st_size
        if size_bytes > MAX_UPLOAD_MB * 1024 * 1024:
            raise ValueError(f"'{display_name}' exceeds the {MAX_UPLOAD_MB} MB upload limit.")

        parsed = parse_document(path, display_name=display_name)
        emb_tag = self.embedder.info.collection_tag

        existing = self.storage.find_document_by_sha(parsed.sha256, emb_tag)
        if existing and self.vector_store.count([existing["id"]]) > 0:
            if chat_id:
                self.storage.attach_document_to_chat(chat_id, existing["id"])
            return existing, True

        doc_id = uuid.uuid4().hex[:12]
        chunk_size = int(self.settings.get("chunk_size", 900))
        chunk_overlap = int(self.settings.get("chunk_overlap", 180))
        chunks = chunk_blocks(
            blocks=parsed.blocks,
            file_name=parsed.file_name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not chunks:
            raise ValueError(f"No indexable text chunks could be created from '{parsed.file_name}'.")

        embeddings = self.embedder.embed_texts([c.embed_text for c in chunks])
        stored_count = self.vector_store.add_chunks(
            doc_id=doc_id,
            file_name=parsed.file_name,
            chunks=chunks,
            embeddings=embeddings,
        )

        record = self.storage.upsert_document(
            doc_id=doc_id,
            file_name=parsed.file_name,
            file_type=parsed.file_type,
            sha256=parsed.sha256,
            size_bytes=parsed.size_bytes,
            page_count=parsed.page_count,
            word_count=parsed.word_count,
            chunk_count=stored_count,
            embedding_tag=emb_tag,
            preview_text=parsed.preview_text,
        )
        if chat_id:
            self.storage.attach_document_to_chat(chat_id, doc_id)
        return record, False

    def ingest_bytes(self, data: bytes, file_name: str, chat_id: str | None = None) -> tuple[dict[str, Any], bool]:
        suffix = os.path.splitext(file_name)[1] or ".txt"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(data)
            tmp_path = Path(tmp.name)
        try:
            return self.ingest_file(tmp_path, file_name=file_name, chat_id=chat_id)
        finally:
            tmp_path.unlink(missing_ok=True)

    def delete_document(self, doc_id: str) -> None:
        self.vector_store.delete_document(doc_id)
        self.storage.delete_document(doc_id)

    # ---------------- Retrieval & Generation ----------------

    def _scope_doc_ids(self, chat_id: str | None) -> list[str] | None:
        if not chat_id:
            return None
        chat = self.storage.get_chat(chat_id)
        if not chat:
            return None
        if chat["scope"] == "all":
            return None
        return list(chat["doc_ids"])

    def retrieve(self, query: str, chat_id: str | None = None, doc_ids: list[str] | None = None) -> list[RetrievedChunk]:
        scoped = doc_ids if doc_ids is not None else self._scope_doc_ids(chat_id)
        return self.retriever.retrieve(
            query=query,
            top_k=int(self.settings.get("top_k", 5)),
            doc_ids=scoped,
            hybrid_alpha=float(self.settings.get("hybrid_alpha", 0.65)),
            min_relevance=float(self.settings.get("min_relevance", 0.05)),
            use_mmr=bool(self.settings.get("use_mmr", True)),
        )

    def get_suggested_prompts(self, chat_id: str | None = None, limit: int = 4) -> list[str]:
        scoped = self._scope_doc_ids(chat_id)
        chunks = self.vector_store.get_chunks(doc_ids=scoped)
        if scoped is not None:
            docs = [d for d in self.storage.list_documents() if d["id"] in scoped]
        else:
            docs = self.storage.list_documents()
        doc_names = [d["file_name"] for d in docs]
        return suggest_questions(chunks, doc_names, limit=limit)

    def serialize_sources(self, sources: list[RetrievedChunk]) -> list[dict[str, Any]]:
        return [
            {
                "chunk_id": s.chunk_id,
                "text": s.text,
                "metadata": s.metadata,
                "vector_score": s.vector_score,
                "bm25_score": s.bm25_score,
                "rrf_score": s.rrf_score,
                "combined_score": s.combined_score,
                "match_terms": s.match_terms,
            }
            for s in sources
        ]

    def generate_stream(
        self,
        query: str,
        sources: list[RetrievedChunk],
        chat_history: list[dict[str, Any]] | None = None,
        action_hint: str = "",
    ) -> tuple[Iterator[str], dict[str, Any]]:
        """Return (token_iterator, run_metadata) using local Ollama or extractive synthesis."""
        gen = self.get_active_generation_info()

        if not sources:
            msg = (
                "I couldn't find any indexed content matching your question in the current scope. "
                "Attach a document (PDF, DOCX, XLSX, CSV, TXT, or MD) to start asking questions, "
                "or switch the search scope to **All documents**."
            )
            return iter([msg]), {"backend": "none", "model": "No matching context"}

        if gen["backend"] == "ollama":
            host = str(self.settings.get("ollama_host", DEFAULT_OLLAMA_HOST))
            model = str(gen["model"])
            temperature = float(self.settings.get("temperature", 0.15))
            max_tokens = int(self.settings.get("max_output_tokens", 512))
            deep_think = bool(self.settings.get("deep_think", False))

            def _wrapped_stream() -> Iterator[str]:
                emitted = False
                try:
                    for token in stream_ollama_answer(
                        host=host,
                        model=model,
                        query=query,
                        sources=sources,
                        chat_history=chat_history,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        deep_think=deep_think,
                        action_hint=action_hint,
                    ):
                        emitted = True
                        yield token
                    if not emitted:
                        yield synthesize_extractive_answer(
                            query, sources, action_hint=action_hint, embedder=self.embedder
                        )
                except Exception as exc:
                    if emitted:
                        yield f"\n\n_(Stream interrupted: {exc})_"
                    else:
                        fallback = synthesize_extractive_answer(
                            query, sources, action_hint=action_hint, embedder=self.embedder
                        )
                        yield f"{fallback}\n\n_(Ollama unavailable: {exc})_"

            return _wrapped_stream(), {"backend": "ollama", "model": model, "deep_think": deep_think}

        answer_text = synthesize_extractive_answer(
            query, sources, action_hint=action_hint, embedder=self.embedder
        )
        return iter([answer_text]), {"backend": "extractive", "model": "Built-in Local RAG"}

    def answer(
        self,
        query: str,
        chat_id: str | None = None,
        action_hint: str = "",
    ) -> tuple[str, list[RetrievedChunk], dict[str, Any]]:
        sources = self.retrieve(query=query, chat_id=chat_id)
        history = self.storage.get_messages(chat_id) if chat_id else []
        stream, meta = self.generate_stream(
            query=query,
            sources=sources,
            chat_history=history,
            action_hint=action_hint,
        )
        text = "".join(stream)
        return text, sources, meta

    def clear_all_data(self, preserve_settings: bool = True) -> None:
        self.vector_store.clear()
        self.storage.clear_all(preserve_settings=preserve_settings)
