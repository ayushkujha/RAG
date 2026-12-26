"""SQLite persistent storage for documents, chat sessions, messages, bookmarks, and settings."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from rag.config import DEFAULT_SETTINGS


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class LocalStorage:
    """Thread-safe lightweight SQLite store for local DocuChat state."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    file_name TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    page_count INTEGER NOT NULL DEFAULT 1,
                    word_count INTEGER NOT NULL DEFAULT 0,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    embedding_tag TEXT NOT NULL DEFAULT '',
                    preview_text TEXT NOT NULL DEFAULT '',
                    bookmarked INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chats (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    doc_ids_json TEXT NOT NULL DEFAULT '[]',
                    scope TEXT NOT NULL DEFAULT 'chat',
                    bookmarked INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (chat_id) REFERENCES chats (id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, id);
                CREATE INDEX IF NOT EXISTS idx_documents_sha ON documents(sha256);
                """
            )

    # ---------------- Settings ----------------

    def get_settings(self) -> dict[str, Any]:
        merged: dict[str, Any] = dict(DEFAULT_SETTINGS)
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value_json FROM settings").fetchall()
        for row in rows:
            try:
                merged[row["key"]] = json.loads(row["value_json"])
            except json.JSONDecodeError:
                continue
        return merged

    def set_setting(self, key: str, value: Any) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO settings (key, value_json) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json
                """,
                (key, json.dumps(value)),
            )

    def update_settings(self, updates: dict[str, Any]) -> None:
        with self._connect() as conn:
            for key, value in updates.items():
                conn.execute(
                    """
                    INSERT INTO settings (key, value_json) VALUES (?, ?)
                    ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json
                    """,
                    (key, json.dumps(value)),
                )

    # ---------------- Documents ----------------

    def find_document_by_sha(self, sha256: str, embedding_tag: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE sha256 = ? AND embedding_tag = ? LIMIT 1",
                (sha256, embedding_tag),
            ).fetchone()
        return self._doc_row_to_dict(row) if row else None

    def upsert_document(
        self,
        doc_id: str,
        file_name: str,
        file_type: str,
        sha256: str,
        size_bytes: int,
        page_count: int,
        word_count: int,
        chunk_count: int,
        embedding_tag: str,
        preview_text: str,
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, file_name, file_type, sha256, size_bytes, page_count,
                    word_count, chunk_count, embedding_tag, preview_text, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    file_name = excluded.file_name,
                    chunk_count = excluded.chunk_count,
                    embedding_tag = excluded.embedding_tag,
                    preview_text = excluded.preview_text
                """,
                (
                    doc_id,
                    file_name,
                    file_type,
                    sha256,
                    size_bytes,
                    page_count,
                    word_count,
                    chunk_count,
                    embedding_tag,
                    preview_text[:1500],
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return self._doc_row_to_dict(row)

    def list_documents(self, bookmarked_only: bool = False) -> list[dict[str, Any]]:
        query = "SELECT * FROM documents"
        if bookmarked_only:
            query += " WHERE bookmarked = 1"
        query += " ORDER BY created_at DESC"
        with self._connect() as conn:
            rows = conn.execute(query).fetchall()
        return [self._doc_row_to_dict(r) for r in rows]

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return self._doc_row_to_dict(row) if row else None

    def toggle_document_bookmark(self, doc_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT bookmarked FROM documents WHERE id = ?", (doc_id,)).fetchone()
            if not row:
                return False
            new_val = 0 if row["bookmarked"] else 1
            conn.execute("UPDATE documents SET bookmarked = ? WHERE id = ?", (new_val, doc_id))
            return bool(new_val)

    def delete_document(self, doc_id: str) -> None:
        with self._connect() as conn:
            # Remove doc_id references from every chat session
            chats = conn.execute("SELECT id, doc_ids_json FROM chats").fetchall()
            for chat in chats:
                ids = json.loads(chat["doc_ids_json"] or "[]")
                if doc_id in ids:
                    ids = [i for i in ids if i != doc_id]
                    conn.execute(
                        "UPDATE chats SET doc_ids_json = ? WHERE id = ?",
                        (json.dumps(ids), chat["id"]),
                    )
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

    # ---------------- Chats ----------------

    def create_chat(self, title: str = "New Chat", doc_ids: list[str] | None = None, scope: str = "chat") -> dict[str, Any]:
        chat_id = uuid.uuid4().hex[:12]
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO chats (id, title, doc_ids_json, scope, bookmarked, created_at, updated_at)
                VALUES (?, ?, ?, ?, 0, ?, ?)
                """,
                (chat_id, title, json.dumps(doc_ids or []), scope, now, now),
            )
            row = conn.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
        return self._chat_row_to_dict(row, message_count=0)

    def list_chats(self, bookmarked_only: bool = False) -> list[dict[str, Any]]:
        where = "WHERE c.bookmarked = 1" if bookmarked_only else ""
        sql = f"""
            SELECT c.*, COUNT(m.id) AS message_count
            FROM chats c
            LEFT JOIN messages m ON m.chat_id = c.id
            {where}
            GROUP BY c.id
            ORDER BY c.updated_at DESC
        """
        with self._connect() as conn:
            rows = conn.execute(sql).fetchall()
        return [self._chat_row_to_dict(r, message_count=int(r["message_count"])) for r in rows]

    def get_chat(self, chat_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT c.*, COUNT(m.id) AS message_count
                FROM chats c
                LEFT JOIN messages m ON m.chat_id = c.id
                WHERE c.id = ?
                GROUP BY c.id
                """,
                (chat_id,),
            ).fetchone()
        return self._chat_row_to_dict(row, message_count=int(row["message_count"])) if row else None

    def rename_chat(self, chat_id: str, title: str) -> None:
        clean = (title or "Untitled Chat").strip()[:80]
        with self._connect() as conn:
            conn.execute(
                "UPDATE chats SET title = ?, updated_at = ? WHERE id = ?",
                (clean, _utc_now(), chat_id),
            )

    def attach_document_to_chat(self, chat_id: str, doc_id: str) -> list[str]:
        with self._connect() as conn:
            row = conn.execute("SELECT doc_ids_json FROM chats WHERE id = ?", (chat_id,)).fetchone()
            if not row:
                return []
            ids = json.loads(row["doc_ids_json"] or "[]")
            if doc_id not in ids:
                ids.append(doc_id)
                conn.execute(
                    "UPDATE chats SET doc_ids_json = ?, updated_at = ? WHERE id = ?",
                    (json.dumps(ids), _utc_now(), chat_id),
                )
            return ids

    def detach_document_from_chat(self, chat_id: str, doc_id: str) -> list[str]:
        with self._connect() as conn:
            row = conn.execute("SELECT doc_ids_json FROM chats WHERE id = ?", (chat_id,)).fetchone()
            if not row:
                return []
            ids = [i for i in json.loads(row["doc_ids_json"] or "[]") if i != doc_id]
            conn.execute(
                "UPDATE chats SET doc_ids_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(ids), _utc_now(), chat_id),
            )
            return ids

    def set_chat_scope(self, chat_id: str, scope: str) -> None:
        clean_scope = "all" if scope == "all" else "chat"
        with self._connect() as conn:
            conn.execute(
                "UPDATE chats SET scope = ?, updated_at = ? WHERE id = ?",
                (clean_scope, _utc_now(), chat_id),
            )

    def toggle_chat_bookmark(self, chat_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT bookmarked FROM chats WHERE id = ?", (chat_id,)).fetchone()
            if not row:
                return False
            new_val = 0 if row["bookmarked"] else 1
            conn.execute("UPDATE chats SET bookmarked = ? WHERE id = ?", (new_val, chat_id))
            return bool(new_val)

    def delete_chat(self, chat_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))

    # ---------------- Messages & History ----------------

    def add_message(
        self,
        chat_id: str,
        role: str,
        content: str,
        sources: list[dict[str, Any]] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> int:
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO messages (chat_id, role, content, sources_json, meta_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (chat_id, role, content, json.dumps(sources or []), json.dumps(meta or {}), now),
            )
            conn.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now, chat_id))
            return int(cur.lastrowid)

    def get_messages(self, chat_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE chat_id = ? ORDER BY id ASC",
                (chat_id,),
            ).fetchall()
        return [self._msg_row_to_dict(r) for r in rows]

    def search_history(self, query: str = "", limit: int = 80) -> list[dict[str, Any]]:
        clean = query.strip()
        with self._connect() as conn:
            if clean:
                like = f"%{clean}%"
                rows = conn.execute(
                    """
                    SELECT m.*, c.title AS chat_title
                    FROM messages m
                    JOIN chats c ON c.id = m.chat_id
                    WHERE m.content LIKE ? OR c.title LIKE ?
                    ORDER BY m.id DESC
                    LIMIT ?
                    """,
                    (like, like, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT m.*, c.title AS chat_title
                    FROM messages m
                    JOIN chats c ON c.id = m.chat_id
                    ORDER BY m.id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        result: list[dict[str, Any]] = []
        for r in rows:
            item = self._msg_row_to_dict(r)
            item["chat_title"] = r["chat_title"]
            result.append(item)
        return result

    def export_chat_markdown(self, chat_id: str) -> str:
        chat = self.get_chat(chat_id)
        if not chat:
            return ""
        messages = self.get_messages(chat_id)
        lines = [
            f"# {chat['title']}",
            "",
            f"_Exported from DocuChat AI on {_utc_now()}_",
            "",
            "---",
            "",
        ]
        for msg in messages:
            label = "You" if msg["role"] == "user" else "DocuChat AI"
            lines.append(f"## {label}")
            lines.append("")
            lines.append(msg["content"])
            lines.append("")
            sources = msg.get("sources") or []
            if sources:
                lines.append("### Sources")
                for idx, src in enumerate(sources, start=1):
                    meta = src.get("metadata") or {}
                    src_name = meta.get("source", "Document")
                    page = meta.get("page", 1)
                    snippet = str(src.get("text", "")).replace("\n", " ")[:220]
                    lines.append(f"- **[{idx}] {src_name} (Page {page}):** {snippet}...")
                lines.append("")
            lines.append("---")
            lines.append("")
        return "\n".join(lines).strip() + "\n"

    def clear_all(self, preserve_settings: bool = True) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM messages")
            conn.execute("DELETE FROM chats")
            conn.execute("DELETE FROM documents")
            if not preserve_settings:
                conn.execute("DELETE FROM settings")

    # ---------------- Row mappers ----------------

    @staticmethod
    def _doc_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "file_name": row["file_name"],
            "file_type": row["file_type"],
            "sha256": row["sha256"],
            "size_bytes": int(row["size_bytes"]),
            "page_count": int(row["page_count"]),
            "word_count": int(row["word_count"]),
            "chunk_count": int(row["chunk_count"]),
            "embedding_tag": row["embedding_tag"],
            "preview_text": row["preview_text"],
            "bookmarked": bool(row["bookmarked"]),
            "created_at": row["created_at"],
        }

    @staticmethod
    def _chat_row_to_dict(row: sqlite3.Row, message_count: int = 0) -> dict[str, Any]:
        return {
            "id": row["id"],
            "title": row["title"],
            "doc_ids": json.loads(row["doc_ids_json"] or "[]"),
            "scope": row["scope"],
            "bookmarked": bool(row["bookmarked"]),
            "message_count": message_count,
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _msg_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": int(row["id"]),
            "chat_id": row["chat_id"],
            "role": row["role"],
            "content": row["content"],
            "sources": json.loads(row["sources_json"] or "[]"),
            "meta": json.loads(row["meta_json"] or "{}"),
            "created_at": row["created_at"],
        }
