"""Persistent ChromaDB vector store scoped by embedding backend and doc_id."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb

from rag.chunker import Chunk


@dataclass(slots=True)
class StoredChunk:
    """A chunk record fetched from ChromaDB."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]


class VectorStore:
    """Thin, safe wrapper around a persistent ChromaDB cosine collection."""

    def __init__(self, db_path: str | Path, collection_tag: str = "minilm384") -> None:
        self.db_path = str(db_path)
        Path(self.db_path).mkdir(parents=True, exist_ok=True)
        self.collection_name = f"docuchat_v2_{collection_tag}"
        self.client = chromadb.PersistentClient(path=self.db_path)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def switch_collection(self, collection_tag: str) -> None:
        target_name = f"docuchat_v2_{collection_tag}"
        if target_name == self.collection_name:
            return
        self.collection_name = target_name
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self, doc_ids: list[str] | None = None) -> int:
        if doc_ids is None:
            return self.collection.count()
        if not doc_ids:
            return 0
        res = self.collection.get(
            where={"doc_id": {"$in": doc_ids}},
            include=[],
        )
        return len(res.get("ids", []))

    def add_chunks(
        self,
        doc_id: str,
        file_name: str,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        batch_size: int = 64,
    ) -> int:
        if not chunks:
            return 0

        # Ensure idempotent re-indexing for this doc_id
        self.delete_document(doc_id)

        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start : start + batch_size]
            batch_embeds = embeddings[start : start + batch_size]
            ids = [f"{doc_id}_{c.chunk_index}" for c in batch_chunks]
            documents = [c.text for c in batch_chunks]
            metadatas = [
                {
                    "doc_id": doc_id,
                    "source": file_name,
                    "page": int(c.page),
                    "section": (c.section or "")[:120],
                    "chunk_index": int(c.chunk_index),
                    "char_count": len(c.text),
                }
                for c in batch_chunks
            ]
            self.collection.upsert(
                ids=ids,
                embeddings=batch_embeds,
                documents=documents,
                metadatas=metadatas,
            )
        return len(chunks)

    def query_dense(
        self,
        query_embedding: list[float],
        top_k: int = 20,
        doc_ids: list[str] | None = None,
    ) -> list[tuple[StoredChunk, float]]:
        total = self.count(doc_ids)
        if total == 0:
            return []

        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(max(1, top_k), total),
            "include": ["documents", "metadatas", "distances"],
        }
        if doc_ids is not None:
            kwargs["where"] = {"doc_id": {"$in": doc_ids}}

        results = self.collection.query(**kwargs)
        ids_list = (results.get("ids") or [[]])[0]
        docs_list = (results.get("documents") or [[]])[0]
        metas_list = (results.get("metadatas") or [[]])[0]
        dists_list = (results.get("distances") or [[]])[0]

        scored: list[tuple[StoredChunk, float]] = []
        for cid, text, meta, dist in zip(ids_list, docs_list, metas_list, dists_list):
            # Chroma cosine distance is in [0, 2]; convert to similarity in [-1, 1] -> clamp [0, 1]
            sim = max(0.0, min(1.0, 1.0 - float(dist)))
            scored.append((StoredChunk(chunk_id=cid, text=text, metadata=dict(meta or {})), sim))
        return scored

    def get_chunks(self, doc_ids: list[str] | None = None) -> list[StoredChunk]:
        if doc_ids is not None and len(doc_ids) == 0:
            return []
        kwargs: dict[str, Any] = {"include": ["documents", "metadatas"]}
        if doc_ids is not None:
            kwargs["where"] = {"doc_id": {"$in": doc_ids}}
        data = self.collection.get(**kwargs)
        ids_list = data.get("ids") or []
        docs_list = data.get("documents") or []
        metas_list = data.get("metadatas") or []
        return [
            StoredChunk(chunk_id=cid, text=doc, metadata=dict(meta or {}))
            for cid, doc, meta in zip(ids_list, docs_list, metas_list)
        ]

    def delete_document(self, doc_id: str) -> None:
        try:
            self.collection.delete(where={"doc_id": doc_id})
        except Exception:
            pass

    def clear(self) -> None:
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
