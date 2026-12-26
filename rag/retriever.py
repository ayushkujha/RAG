"""Hybrid retrieval combining ChromaDB dense vectors, Okapi BM25, RRF, and MMR."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from rag.config import DEFAULT_SUGGESTIONS
from rag.embeddings import LocalEmbedder
from rag.vector_store import StoredChunk, VectorStore

WORD_RE = re.compile(r"[a-z0-9][a-z0-9_+#.-]*")

STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "for", "of", "with",
        "by", "from", "as", "is", "was", "are", "were", "be", "been", "being", "have", "has",
        "had", "do", "does", "did", "will", "would", "could", "should", "can", "may", "might",
        "this", "that", "these", "those", "it", "its", "they", "them", "their", "we", "our",
        "you", "your", "i", "me", "my", "about", "what", "which", "who", "whom", "where",
        "when", "why", "how", "all", "any", "both", "each", "few", "more", "most", "other",
        "some", "such", "no", "not", "only", "same", "so", "than", "too", "very", "just",
        "into", "over", "after", "before", "between", "under", "again", "there", "here",
        "also", "then", "give", "tell", "show", "find", "list", "please", "document",
        "documents", "file", "files", "pdf", "page", "pages", "uploaded", "attached",
    }
)


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    tokens = WORD_RE.findall(text.lower())
    if not drop_stopwords:
        return tokens
    return [t for t in tokens if len(t) >= 2 and t not in STOPWORDS]


@dataclass(slots=True)
class RetrievedChunk:
    """Ranked chunk returned by hybrid retrieval with full score transparency."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]
    vector_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    combined_score: float = 0.0
    match_terms: list[str] = field(default_factory=list)


def _bm25_rank(
    query_tokens: list[str],
    chunks: list[StoredChunk],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[StoredChunk, float]]:
    if not query_tokens or not chunks:
        return []

    n_docs = len(chunks)
    tokenized_docs = [
        tokenize(f"{c.metadata.get('section', '')} {c.text}", drop_stopwords=True)
        for c in chunks
    ]
    doc_lens = [len(td) for td in tokenized_docs]
    avgdl = sum(doc_lens) / max(1, n_docs)
    if avgdl == 0:
        return []

    doc_freqs: Counter[str] = Counter()
    doc_counters: list[Counter[str]] = []
    for td in tokenized_docs:
        cnt = Counter(td)
        doc_counters.append(cnt)
        for term in cnt:
            doc_freqs[term] += 1

    q_unique = list(dict.fromkeys(query_tokens))
    scored: list[tuple[StoredChunk, float]] = []
    for chunk, cnt, dlen in zip(chunks, doc_counters, doc_lens):
        if dlen == 0:
            continue
        score = 0.0
        for term in q_unique:
            tf = cnt.get(term, 0)
            if tf == 0:
                continue
            df = doc_freqs[term]
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dlen / avgdl))
            score += idf * ((tf * (k1 + 1.0)) / denom)
        if score > 0:
            scored.append((chunk, score))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored


def _jaccard_overlap(text_a: str, text_b: str) -> float:
    set_a = set(tokenize(text_a, drop_stopwords=True))
    set_b = set(tokenize(text_b, drop_stopwords=True))
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def _select_mmr(
    candidates: list[RetrievedChunk],
    top_k: int,
    lambda_mult: float = 0.72,
) -> list[RetrievedChunk]:
    if len(candidates) <= top_k:
        return candidates

    selected: list[RetrievedChunk] = [candidates[0]]
    remaining = candidates[1:]

    while len(selected) < top_k and remaining:
        best_idx = 0
        best_mmr = -1e9
        for idx, cand in enumerate(remaining):
            redundancy = max(_jaccard_overlap(cand.text, s.text) for s in selected)
            mmr = lambda_mult * cand.combined_score - (1.0 - lambda_mult) * redundancy
            if mmr > best_mmr:
                best_mmr = mmr
                best_idx = idx
        selected.append(remaining.pop(best_idx))
    return selected


def _is_broad_query(query: str) -> bool:
    lower = query.lower()
    markers = (
        "summarize",
        "summary",
        "overview",
        "main topic",
        "main idea",
        "key point",
        "key takeaway",
        "compare",
        "difference",
        "extract all",
        "important details",
        "everything about",
        "list all",
    )
    return any(m in lower for m in markers)


class HybridRetriever:
    """Fuses dense semantic search with BM25 lexical search using Reciprocal Rank Fusion."""

    def __init__(self, embedder: LocalEmbedder, vector_store: VectorStore) -> None:
        self.embedder = embedder
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        doc_ids: list[str] | None = None,
        hybrid_alpha: float = 0.65,
        min_relevance: float = 0.05,
        use_mmr: bool = True,
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        all_chunks = self.vector_store.get_chunks(doc_ids=doc_ids)
        if not all_chunks:
            return []

        top_k = max(1, min(int(top_k), len(all_chunks)))
        alpha = max(0.0, min(1.0, float(hybrid_alpha)))

        # Broad overview/summary queries benefit from evenly distributed coverage across docs
        if _is_broad_query(query) and len(all_chunks) > top_k:
            return self._retrieve_broad_plus_relevant(
                query=query,
                all_chunks=all_chunks,
                top_k=top_k,
                doc_ids=doc_ids,
                alpha=alpha,
                rrf_k=rrf_k,
            )

        candidate_k = max(top_k * 4, 20)
        q_tokens = tokenize(query, drop_stopwords=True)
        q_embed = self.embedder.embed_query(query)

        dense_ranked = self.vector_store.query_dense(
            query_embedding=q_embed,
            top_k=candidate_k,
            doc_ids=doc_ids,
        )
        bm25_ranked = _bm25_rank(q_tokens, all_chunks)[:candidate_k]

        chunk_map: dict[str, StoredChunk] = {}
        vec_scores: dict[str, float] = {}
        vec_ranks: dict[str, int] = {}
        for rank, (chunk, score) in enumerate(dense_ranked, start=1):
            chunk_map[chunk.chunk_id] = chunk
            vec_scores[chunk.chunk_id] = score
            vec_ranks[chunk.chunk_id] = rank

        max_bm25 = max((s for _, s in bm25_ranked), default=1.0) or 1.0
        bm25_scores: dict[str, float] = {}
        bm25_ranks: dict[str, int] = {}
        for rank, (chunk, score) in enumerate(bm25_ranked, start=1):
            chunk_map[chunk.chunk_id] = chunk
            bm25_scores[chunk.chunk_id] = score / max_bm25
            bm25_ranks[chunk.chunk_id] = rank

        if not chunk_map:
            return []

        lower_query = query.lower().strip()
        q_set = set(q_tokens)
        candidates: list[RetrievedChunk] = []

        for cid, chunk in chunk_map.items():
            v_score = vec_scores.get(cid, 0.0)
            b_score = bm25_scores.get(cid, 0.0)
            rrf = 0.0
            if cid in vec_ranks:
                rrf += alpha / (rrf_k + vec_ranks[cid])
            if cid in bm25_ranks:
                rrf += (1.0 - alpha) / (rrf_k + bm25_ranks[cid])

            # Normalize RRF roughly to [0, 1] relative to theoretical rank-1 max
            rrf_norm = rrf * (rrf_k + 1.0)

            chunk_lower = chunk.text.lower()
            chunk_terms = set(tokenize(chunk.text, drop_stopwords=True))
            matched = sorted(q_set & chunk_terms)

            phrase_boost = 0.12 if (len(lower_query) >= 6 and lower_query in chunk_lower) else 0.0
            combined = 0.55 * rrf_norm + 0.30 * v_score + 0.15 * b_score + phrase_boost
            combined = min(1.0, combined)

            if max(v_score, b_score) < min_relevance and not matched:
                continue

            candidates.append(
                RetrievedChunk(
                    chunk_id=cid,
                    text=chunk.text,
                    metadata=chunk.metadata,
                    vector_score=round(v_score, 4),
                    bm25_score=round(b_score, 4),
                    rrf_score=round(rrf_norm, 4),
                    combined_score=round(combined, 4),
                    match_terms=matched[:8],
                )
            )

        if not candidates:
            # Never return empty when documents exist if dense gave results — let top result through
            if dense_ranked:
                c, vs = dense_ranked[0]
                return [
                    RetrievedChunk(
                        chunk_id=c.chunk_id,
                        text=c.text,
                        metadata=c.metadata,
                        vector_score=round(vs, 4),
                        combined_score=round(vs, 4),
                    )
                ]
            return []

        # For short queries asking about the document's identity/author/name, include chunk 0
        lower_q = query.lower()
        name_hints = ("name", "who is", "candidate", "author", "person", "resume", "cv", "email", "phone", "contact", "cgpa", "gpa")
        if any(h in lower_q for h in name_hints):
            zero_chunks = [c for c in all_chunks if int(c.metadata.get("chunk_index", -1)) == 0]
            existing_ids = {r.chunk_id for r in candidates}
            for zc in zero_chunks:
                if zc.chunk_id not in existing_ids:
                    candidates.append(
                        RetrievedChunk(
                            chunk_id=zc.chunk_id,
                            text=zc.text,
                            metadata=zc.metadata,
                            vector_score=vec_scores.get(zc.chunk_id, 0.0),
                            bm25_score=bm25_scores.get(zc.chunk_id, 0.0),
                            rrf_score=0.55,
                            combined_score=max(0.55, vec_scores.get(zc.chunk_id, 0.0)),
                            match_terms=sorted(q_set & set(tokenize(f"{zc.metadata.get('section', '')} {zc.text}", drop_stopwords=True)))[:8],
                        )
                    )

        candidates.sort(key=lambda r: r.combined_score, reverse=True)
        if use_mmr:
            return _select_mmr(candidates, top_k=top_k)
        return candidates[:top_k]

    def _retrieve_broad_plus_relevant(
        self,
        query: str,
        all_chunks: list[StoredChunk],
        top_k: int,
        doc_ids: list[str] | None,
        alpha: float,
        rrf_k: int,
    ) -> list[RetrievedChunk]:
        by_doc: dict[str, list[StoredChunk]] = {}
        for ch in all_chunks:
            did = str(ch.metadata.get("doc_id", "default"))
            by_doc.setdefault(did, []).append(ch)
        for chs in by_doc.values():
            chs.sort(key=lambda c: int(c.metadata.get("chunk_index", 0)))

        # Pick evenly spaced representative chunks per document so summaries span the whole doc
        picked: list[StoredChunk] = []
        doc_keys = list(by_doc.keys())
        per_doc = max(1, math.ceil(top_k / max(1, len(doc_keys))))
        for did in doc_keys:
            chs = by_doc[did]
            if len(chs) <= per_doc:
                picked.extend(chs)
            else:
                # Always include index 0 so titles, summaries, and headers appear in overviews
                step = (len(chs) - 1) / max(1, per_doc - 1)
                indices = sorted({0} | {round(i * step) for i in range(per_doc)})
                for idx in indices[:per_doc]:
                    picked.append(chs[idx])

        # Also score with dense search so citations carry meaningful relevance scores
        q_embed = self.embedder.embed_query(query)
        dense_scores = {
            c.chunk_id: s
            for c, s in self.vector_store.query_dense(q_embed, top_k=len(all_chunks), doc_ids=doc_ids)
        }
        q_set = set(tokenize(query, drop_stopwords=True))

        # Prioritize top-ranked chunks up to top_k while keeping multi-doc balance
        results: list[RetrievedChunk] = []
        for ch in picked[:top_k]:
            vs = dense_scores.get(ch.chunk_id, 0.0)
            matched = sorted(q_set & set(tokenize(ch.text, drop_stopwords=True)))
            results.append(
                RetrievedChunk(
                    chunk_id=ch.chunk_id,
                    text=ch.text,
                    metadata=ch.metadata,
                    vector_score=round(vs, 4),
                    bm25_score=0.0,
                    rrf_score=round(1.0 / (1.0 + len(results) / (rrf_k / 10)), 4),
                    combined_score=round(max(0.35, vs), 4),
                    match_terms=matched[:6],
                )
            )
        return results


def suggest_questions(chunks: list[StoredChunk], doc_names: list[str], limit: int = 4) -> list[str]:
    """Generate grounded suggested prompts from actual uploaded document sections & key terms."""
    if not chunks:
        return DEFAULT_SUGGESTIONS[:limit]

    sections: list[str] = []
    seen_sec: set[str] = set()
    term_counts: Counter[str] = Counter()

    for ch in chunks[:80]:
        sec = str(ch.metadata.get("section") or "").strip()
        if sec and 4 <= len(sec) <= 52 and sec.lower() not in {"overview", "untitled"}:
            clean_sec = re.sub(r"\s*\(rows \d+-\d+\)$", "", sec).strip()
            key = clean_sec.lower()
            if clean_sec and key not in seen_sec:
                seen_sec.add(key)
                sections.append(clean_sec)
        for tok in tokenize(ch.text, drop_stopwords=True):
            if len(tok) >= 4 and not tok.isdigit():
                term_counts[tok] += 1

    suggestions: list[str] = []
    if len(doc_names) >= 2:
        suggestions.append(f"Compare {doc_names[0]} and {doc_names[1]}")
    else:
        suggestions.append(f"Summarize {doc_names[0]}" if doc_names else "Summarize this document")

    if sections:
        suggestions.append(f"Explain the section on {sections[0]}")
    if len(sections) >= 2:
        suggestions.append(f"Key takeaways from {sections[1]}")
    elif term_counts:
        top_term = term_counts.most_common(1)[0][0]
        suggestions.append(f"What does the document say about {top_term}?")

    suggestions.append("Extract key facts, numbers, and definitions")

    deduped: list[str] = []
    for s in suggestions:
        if s not in deduped:
            deduped.append(s)
    for fallback in DEFAULT_SUGGESTIONS:
        if len(deduped) >= limit:
            break
        if fallback not in deduped:
            deduped.append(fallback)
    return deduped[:limit]
