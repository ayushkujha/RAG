"""Structure-aware recursive chunking with overlap and page/section metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass

from rag.parsers import DocumentBlock


@dataclass(slots=True)
class Chunk:
    """A single indexed passage preserving clean display text and metadata."""

    chunk_index: int
    text: str
    embed_text: str
    page: int
    section: str
    char_start: int
    char_end: int
    token_estimate: int


_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "]


def _split_recursive(text: str, max_chars: int, sep_index: int = 0) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    if sep_index >= len(_SEPARATORS):
        return [text[i : i + max_chars].strip() for i in range(0, len(text), max_chars) if text[i : i + max_chars].strip()]

    sep = _SEPARATORS[sep_index]
    parts = text.split(sep)
    if len(parts) == 1:
        return _split_recursive(text, max_chars, sep_index + 1)

    pieces: list[str] = []
    keep_sep = sep in (". ", "? ", "! ", "; ", ", ")
    current = ""

    for idx, part in enumerate(parts):
        suffix = sep.rstrip() if (keep_sep and idx < len(parts) - 1) else ""
        token = (part + suffix).strip()
        if not token:
            continue

        joiner = " " if sep != "\n\n" else "\n\n"
        if sep == "\n":
            joiner = "\n"

        candidate = f"{current}{joiner}{token}" if current else token
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                pieces.append(current)
                current = ""
            if len(token) <= max_chars:
                current = token
            else:
                pieces.extend(_split_recursive(token, max_chars, sep_index + 1))

    if current:
        pieces.append(current)
    return pieces


def _tail_overlap(text: str, overlap_chars: int) -> str:
    if overlap_chars <= 0 or not text:
        return ""
    if len(text) <= overlap_chars:
        return text
    snippet = text[-overlap_chars:]
    # Start cleanly at a word or sentence boundary when possible
    space_idx = snippet.find(" ")
    if 0 < space_idx < len(snippet) - 15:
        snippet = snippet[space_idx + 1 :]
    return snippet.strip()


def chunk_blocks(
    blocks: list[DocumentBlock],
    file_name: str,
    chunk_size: int = 900,
    chunk_overlap: int = 180,
) -> list[Chunk]:
    """Split parsed document blocks into overlapping, boundary-respecting chunks."""
    chunk_size = max(250, int(chunk_size))
    chunk_overlap = max(0, min(int(chunk_overlap), chunk_size // 2))

    chunks: list[Chunk] = []
    global_idx = 0
    running_offset = 0

    for block in blocks:
        clean_text = re.sub(r"\n{3,}", "\n\n", block.text).strip()
        if not clean_text:
            continue

        raw_pieces = _split_recursive(clean_text, max_chars=chunk_size)
        prev_tail = ""

        for piece in raw_pieces:
            if prev_tail and len(prev_tail) + 1 + len(piece) <= int(chunk_size * 1.25):
                merged = f"{prev_tail} {piece}".strip()
            else:
                merged = piece.strip()

            merged = re.sub(r"[ \t]{2,}", " ", merged).strip()
            if len(merged) < 12 and len(raw_pieces) > 1:
                continue

            header_parts = [f"Document: {file_name}", f"Page: {block.page}"]
            if block.section:
                header_parts.append(f"Section: {block.section}")
            embed_text = f"[{' | '.join(header_parts)}]\n{merged}"

            start = running_offset
            end = start + len(merged)
            token_estimate = max(1, len(merged.split()))

            chunks.append(
                Chunk(
                    chunk_index=global_idx,
                    text=merged,
                    embed_text=embed_text,
                    page=max(1, int(block.page)),
                    section=block.section,
                    char_start=start,
                    char_end=end,
                    token_estimate=token_estimate,
                )
            )
            global_idx += 1
            running_offset = end
            prev_tail = _tail_overlap(piece, chunk_overlap)

    return chunks
