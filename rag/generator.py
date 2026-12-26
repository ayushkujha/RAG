"""Keyless local answer generation: built-in semantic Extractive RAG (default, instant) & optional Ollama."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterator

import httpx
import numpy as np

from rag.config import DEFAULT_OLLAMA_HOST
from rag.embeddings import LocalEmbedder
from rag.retriever import RetrievedChunk, tokenize

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
EMBED_MODEL_HINTS = ("embed", "bge", "minilm", "nomic-embed", "mxbai-embed", "e5-")

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+?\d[\d\s\-()]{8,17}\d)")
LINK_RE = re.compile(r"(?:https?://\S+|(?:linkedin\.com|github\.com|[\w-]+\.vercel\.app|[\w-]+\.streamlit\.app)\S*)", re.IGNORECASE)
GPA_RE = re.compile(r"\b(?:CGPA|GPA|SGPA)\s*[:\-]?\s*([0-9]+(?:\.[0-9]+)?(?:\s*/\s*(?:10|4(?:\.0)?))?)", re.IGNORECASE)
PERCENT_RE = re.compile(r"\b\d{1,3}(?:\.\d+)?%")
YEAR_RANGE_RE = re.compile(r"\b(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+)?(?:19|20)\d{2}(?:\s*[–\-]\s*(?:Present|(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+)?(?:19|20)\d{2}))?", re.IGNORECASE)

# Generic filler nouns in natural questions that should not dilute keyword matching
QUERY_NOISE_WORDS = frozenset(
    {
        "person", "candidate", "individual", "guy", "someone", "user", "author", "name",
        "thing", "stuff", "place", "kind", "type", "part", "info", "information", "details",
        "tell", "please", "give", "say", "says", "said", "according", "mentioned", "listed",
    }
)


@dataclass(frozen=True, slots=True)
class OllamaStatus:
    """Live probe snapshot of a local Ollama server."""

    available: bool
    host: str
    models: list[dict[str, object]]
    recommended_model: str
    error: str = ""


def _system_ram_gb() -> float:
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
            return stat.ullTotalPhys / (1024**3)
    except Exception:
        pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return kb / (1024**2)
    except Exception:
        pass
    return 8.0


def _pick_recommended_model(models: list[dict[str, object]]) -> str:
    if not models:
        return ""

    ram_gb = _system_ram_gb()
    max_size_gb = 2.4 if ram_gb <= 10.0 else max(3.5, ram_gb * 0.45)

    def score_model(m: dict[str, object]) -> tuple[int, float]:
        name = str(m.get("name", "")).lower()
        size_gb = float(m.get("size_gb", 0.0) or 0.0)
        fits = 1 if (size_gb == 0.0 or size_gb <= max_size_gb) else 0
        is_general = 1 if ("coder" not in name and "code" not in name) else 0
        pref = 0.0
        if any(k in name for k in ("qwen2.5:3b", "qwen2.5:1.5b", "llama3.2:3b", "llama3.2:1b", "gemma3:1b")):
            pref = 3.0
        elif any(k in name for k in ("qwen3.5:4b", "gemma3:4b", "phi4-mini", "qwen3", "llama", "mistral", "phi", "gemma")):
            pref = 2.0
        elif "coder" in name:
            pref = 1.5
        return (fits, pref + is_general * 0.4 - abs(size_gb - 1.9) * 0.12)

    ranked = sorted(models, key=score_model, reverse=True)
    return str(ranked[0].get("name", ""))


def detect_ollama(host: str = DEFAULT_OLLAMA_HOST, timeout: float = 1.5) -> OllamaStatus:
    """Probe local Ollama daemon and list installed chat models."""
    clean_host = host.rstrip("/")
    try:
        resp = httpx.get(f"{clean_host}/api/tags", timeout=timeout)
        resp.raise_for_status()
        raw_models = resp.json().get("models", [])
    except Exception as exc:
        return OllamaStatus(
            available=False,
            host=clean_host,
            models=[],
            recommended_model="",
            error=str(exc),
        )

    chat_models: list[dict[str, object]] = []
    for item in raw_models:
        name = str(item.get("name", ""))
        lower = name.lower()
        if any(hint in lower for hint in EMBED_MODEL_HINTS):
            continue
        details = item.get("details") or {}
        size_bytes = int(item.get("size", 0) or 0)
        chat_models.append(
            {
                "name": name,
                "size_gb": round(size_bytes / (1024**3), 2) if size_bytes else 0.0,
                "param_size": str(details.get("parameter_size", "")),
                "quantization": str(details.get("quantization_level", "")),
                "family": str(details.get("family", "")),
            }
        )

    recommended = _pick_recommended_model(chat_models)
    return OllamaStatus(
        available=True,
        host=clean_host,
        models=chat_models,
        recommended_model=recommended,
    )


def _format_context(sources: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for idx, src in enumerate(sources, start=1):
        name = src.metadata.get("source", "Document")
        page = src.metadata.get("page", 1)
        sec = src.metadata.get("section", "")
        header = f"[{idx}] {name} — Page {page}" + (f" ({sec})" if sec else "")
        blocks.append(f"{header}\n{src.text}")
    return "\n\n---\n\n".join(blocks)


def _build_system_prompt(action_hint: str = "") -> str:
    extra = ""
    if action_hint == "summarize":
        extra = "Organize the answer as a crisp executive summary followed by bulleted key takeaways."
    elif action_hint == "compare":
        extra = "Highlight similarities and differences clearly, using a short markdown table if helpful."
    elif action_hint == "extract":
        extra = "Extract exact facts, definitions, formulas, dates, and numbers as structured bullet points or a table."
    elif action_hint == "explain":
        extra = "Explain the concepts in plain, accessible language with concrete details from the sources."

    return (
        "You are DocuChat AI, a precise, grounded document assistant running locally. "
        "Answer the user's question strictly using ONLY the numbered source excerpts provided below.\n"
        "Rules:\n"
        "1. Cite supporting facts inline using bracketed numbers like [1] or [2] that match the source excerpts.\n"
        "2. If the provided sources do not contain enough information to answer, clearly say so without guessing.\n"
        "3. Be concise, well-structured, and accurate. Do not invent citations or page numbers.\n"
        f"{extra}"
    ).strip()


def stream_ollama_answer(
    host: str,
    model: str,
    query: str,
    sources: list[RetrievedChunk],
    chat_history: list[dict[str, object]] | None = None,
    temperature: float = 0.15,
    max_tokens: int = 512,
    deep_think: bool = False,
    action_hint: str = "",
) -> Iterator[str]:
    """Stream grounded tokens from an optional local Ollama server via /api/chat."""
    clean_host = host.rstrip("/")
    # Keep prompt tight so CPU inference stays responsive
    trimmed_sources = sources[:4]
    context_str = _format_context(trimmed_sources)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": _build_system_prompt(action_hint)}
    ]

    if chat_history:
        for msg in chat_history[-2:]:
            role = str(msg.get("role", "user"))
            if role in ("user", "assistant"):
                content = str(msg.get("content", "")).strip()
                if content:
                    messages.append({"role": role, "content": content[:600]})

    user_content = (
        f"Source Excerpts:\n\n{context_str}\n\n"
        f"Question: {query}\n\n"
        "Provide a clear, grounded answer with inline citations like [1], [2]."
    )
    messages.append({"role": "user", "content": user_content})

    payload: dict[str, object] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "keep_alive": "10m",
        "options": {
            "temperature": float(temperature),
            "num_predict": int(max_tokens),
            "num_ctx": 2048,
        },
    }
    if any(tag in model.lower() for tag in ("qwen3", "deepseek-r1", "r1:")):
        payload["think"] = bool(deep_think)

    with httpx.stream(
        "POST",
        f"{clean_host}/api/chat",
        json=payload,
        timeout=httpx.Timeout(connect=5.0, read=120.0, write=15.0, pool=5.0),
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line:
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError:
                continue
            msg = chunk.get("message") or {}
            token = msg.get("content") or ""
            if token:
                yield str(token)
            if chunk.get("done"):
                break


# ---------------- Zero-Ollama Built-In Semantic Extractive QA ----------------

def _detect_intent(query: str, action_hint: str) -> str:
    if action_hint:
        return action_hint
    lower = query.lower()
    if any(w in lower for w in ("summarize", "summary", "overview", "tl;dr", "tldr")):
        return "summarize"
    if any(w in lower for w in ("compare", "difference", "versus", " vs ")):
        return "compare"
    if any(w in lower for w in ("extract", "list all", "numbers", "dates", "table", "facts", "details", "contact")):
        return "extract"
    if any(w in lower for w in ("explain", "what is", "how does", "why ")):
        return "explain"
    return "ask"


def _extract_units(text: str) -> list[str]:
    """Split chunk into crisp lines, bullet items, and sentences without dropping short headings."""
    # Rejoin PDF soft line-break hyphenations cleanly while preserving compound words like 'distress-score'
    cleaned = re.sub(r"([A-Za-z])-\s*\n\s*([a-zA-Z])", r"\1-\2", text)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

    units: list[str] = []
    # Keep bullet items intact and split long paragraphs by sentence
    raw_lines = [ln.strip() for ln in re.split(r"\n+|(?=\s*•\s+)", cleaned) if ln.strip()]

    # Merge broken PDF wrap lines (lowercase start or trailing hyphen/conjunction)
    merged: list[str] = []
    for ln in raw_lines:
        clean_ln = re.sub(r"^[•*\-–]\s*", "", ln).strip()
        if not clean_ln:
            continue
        is_heading = (
            len(clean_ln) <= 42
            and not clean_ln.endswith(".")
            and (clean_ln.isupper() or clean_ln.istitle())
        )
        if (
            merged
            and not ln.startswith("•")
            and not is_heading
            and len(merged[-1]) < 150
            and clean_ln[0].islower()
            and not merged[-1].endswith((".", ":", "|"))
        ):
            merged[-1] = f"{merged[-1]} {clean_ln}"
        else:
            merged.append(clean_ln)

    for item in merged:
        if len(item) > 260:
            parts = [p.strip() for p in SENTENCE_SPLIT_RE.split(item) if p.strip()]
            units.extend(parts if parts else [item[:260]])
        else:
            units.append(item)

    # Filter trivial fragments while keeping short names/titles (>= 4 chars, >= 1 word)
    result: list[str] = []
    seen: set[str] = set()
    for u in units:
        u_norm = re.sub(r"\s+", " ", u).strip()
        if len(u_norm) < 4:
            continue
        key = u_norm.lower()
        if key not in seen:
            seen.add(key)
            result.append(u_norm)
    return result


def _is_section_header(line: str) -> bool:
    letters = [c for c in line if c.isalpha()]
    return bool(letters) and len(line) <= 36 and line.isupper() and len(line.split()) <= 4 and not re.search(r"\d", line)


def _format_name_case(raw: str) -> str:
    if raw.isupper() and len(raw.split()) >= 2:
        return " ".join(w.capitalize() for w in raw.split())
    return raw.strip()


def _try_direct_factoid(query: str, sources: list[RetrievedChunk]) -> str | None:
    """Fast deterministic extractors for common factoid questions (supports multi-field queries like 'cgpa and email')."""
    lower = query.lower().strip()
    all_lines: list[tuple[int, str]] = []
    for idx, src in enumerate(sources, start=1):
        for line in _extract_units(src.text):
            all_lines.append((idx, line))

    answers: list[str] = []

    # 1. Person / candidate / author name
    if any(p in lower for p in ("name of the person", "person's name", "whose resume", "candidate name", "who is this", "what is the name", "what is his name", "what is her name", "name of candidate", "author name")):
        name_hit: str | None = None
        for idx, line in all_lines:
            m = re.match(r"^(?:full\s+)?name\s*[:\-]\s*([A-Z][A-Za-z.'\-]+(?:\s+[A-Z][A-Za-z.'\-]+){1,3})$", line, re.IGNORECASE)
            if m:
                name_hit = f"The name listed is **{_format_name_case(m.group(1))}**. [{idx}]"
                break

        if not name_hit:
            skip = {"CERTIFICATIONS", "EDUCATION", "EXPERIENCE", "PROJECTS", "SKILLS", "SUMMARY", "OVERVIEW", "LEADERSHIP EXPERIENCE", "TECHNICAL SKILLS"}
            for idx, src in enumerate(sources, start=1):
                sec = str(src.metadata.get("section") or "").strip()
                words = sec.split()
                if (
                    2 <= len(words) <= 4
                    and not re.search(r"\d|[@|/]", sec)
                    and all(w.isalpha() for w in words)
                    and sec.upper() not in skip
                    and (sec.isupper() or all(w[0].isupper() for w in words))
                ):
                    name_hit = f"The name of the person is **{_format_name_case(sec)}**. [{idx}]"
                    break

        if not name_hit:
            skip = {"CERTIFICATIONS", "EDUCATION", "EXPERIENCE", "PROJECTS", "SKILLS", "SUMMARY", "OVERVIEW", "LEADERSHIP EXPERIENCE", "TECHNICAL SKILLS"}
            for idx, line in all_lines[:10]:
                words = line.split()
                if (
                    2 <= len(words) <= 4
                    and all(w.isalpha() for w in words)
                    and line.upper() not in skip
                    and (line.isupper() or all(w[0].isupper() for w in words))
                ):
                    name_hit = f"The name of the person is **{_format_name_case(line)}**. [{idx}]"
                    break

        if name_hit:
            answers.append(name_hit)

    # 2. Email
    if any(w in lower for w in ("email", "e-mail", "mail id", "gmail")):
        found: list[tuple[int, str]] = []
        for idx, src in enumerate(sources, start=1):
            for m in EMAIL_RE.findall(src.text):
                if all(m != f[1] for f in found):
                    found.append((idx, m))
        if found:
            parts = [f"**{val}** [{idx}]" for idx, val in found[:3]]
            answers.append("Email: " + ", ".join(parts))

    # 3. Phone / mobile / contact number
    if any(w in lower for w in ("phone", "mobile", "contact number", "whatsapp")):
        for idx, src in enumerate(sources, start=1):
            m = PHONE_RE.search(src.text)
            if m:
                answers.append(f"Phone: **{m.group(0).strip()}** [{idx}]")
                break

    # 4. CGPA / GPA / SGPA
    if any(w in lower for w in ("cgpa", "gpa", "sgpa", "grade point")):
        for idx, src in enumerate(sources, start=1):
            m = GPA_RE.search(src.text)
            if m:
                answers.append(f"CGPA/GPA: **{m.group(1).strip()}** [{idx}]")
                break

    # 5. GitHub / LinkedIn / Links
    if any(w in lower for w in ("github", "linkedin", "portfolio", "website", "url", "link")):
        target = next((k for k in ("github", "linkedin") if k in lower), "")
        found_links: list[tuple[int, str]] = []
        for idx, src in enumerate(sources, start=1):
            for link in LINK_RE.findall(src.text):
                if target and target not in link.lower():
                    continue
                clean_link = link.rstrip(".,);")
                if all(clean_link != fl[1] for fl in found_links):
                    found_links.append((idx, clean_link))
        if found_links:
            parts = [f"`{link}` [{idx}]" for idx, link in found_links[:4]]
            answers.append("Links: " + ", ".join(parts))

    if not answers:
        return None
    if len(answers) == 1:
        return answers[0]
    return "\n".join(f"- {a}" for a in answers)


def _semantic_scores(
    query: str,
    unit_texts: list[str],
    embedder: LocalEmbedder | None,
) -> np.ndarray:
    if not unit_texts or embedder is None or not embedder.info.is_neural:
        return np.zeros(len(unit_texts), dtype=np.float32)
    try:
        q_vec = np.array(embedder.embed_query(query), dtype=np.float32)
        # Cap batch for instant response even on huge retrieved sets
        u_vecs = np.array(embedder.embed_texts(unit_texts), dtype=np.float32)
        sims = u_vecs @ q_vec
        return np.clip(sims, 0.0, 1.0)
    except Exception:
        return np.zeros(len(unit_texts), dtype=np.float32)


def _summarize_extractive(
    sources: list[RetrievedChunk],
    embedder: LocalEmbedder | None,
) -> str:
    """Centroid-diverse extractive summary across all retrieved sections (zero Ollama)."""
    pool: list[tuple[int, str, str]] = []  # (cite_idx, text, section)
    for idx, src in enumerate(sources, start=1):
        sec = str(src.metadata.get("section") or "")
        for line in _extract_units(src.text):
            if _is_section_header(line):
                continue
            if len(line) < 16:
                continue
            pool.append((idx, line, sec))

    if not pool:
        return f"Here is the main passage from your document:\n\n- {sources[0].text[:400].strip()} [1]"

    # Cap pool so summary stays snappy (< 0.15s)
    pool = pool[:60]
    texts = [p[1] for p in pool]

    # Pick representative centroid lines using in-process MiniLM embeddings when available
    if embedder is not None and embedder.info.is_neural and len(texts) > 3:
        try:
            vecs = np.array(embedder.embed_texts(texts), dtype=np.float32)
            centroid = vecs.mean(axis=0)
            c_norm = float(np.linalg.norm(centroid))
            if c_norm > 1e-9:
                centroid /= c_norm
            centrality = np.clip(vecs @ centroid, 0.0, 1.0)
        except Exception:
            vecs = None
            centrality = np.ones(len(texts), dtype=np.float32) * 0.5
    else:
        vecs = None
        centrality = np.ones(len(texts), dtype=np.float32) * 0.5

    # Include first meaningful identity/summary line + diverse salient lines across chunks
    picked_indices: list[int] = []
    used_sources: set[int] = set()
    max_points = 7

    # Rank by centrality + balanced informativeness (prefer lines 35-220 chars)
    scored: list[tuple[float, int]] = []
    for i, (cite_idx, line, _) in enumerate(pool):
        len_score = 0.25 if 35 <= len(line) <= 220 else 0.05
        lead_bonus = 0.18 if i == 0 else 0.0
        scored.append((float(centrality[i]) + len_score + lead_bonus, i))
    scored.sort(key=lambda x: x[0], reverse=True)

    # First pass: ensure every retrieved chunk contributes up to 1 top point for full coverage
    for _, i in scored:
        cite_idx = pool[i][0]
        if cite_idx not in used_sources:
            picked_indices.append(i)
            used_sources.add(cite_idx)
            if len(picked_indices) >= max_points:
                break

    # Second pass: fill remaining slots with diverse high-centrality lines
    for _, i in scored:
        if len(picked_indices) >= max_points:
            break
        if i in picked_indices:
            continue
        if vecs is not None:
            redundancy = max(float(np.dot(vecs[i], vecs[j])) for j in picked_indices)
            if redundancy > 0.78:
                continue
        else:
            si = set(tokenize(texts[i], drop_stopwords=True))
            if any((len(si & set(tokenize(texts[j], drop_stopwords=True))) / max(1, len(si))) > 0.65 for j in picked_indices):
                continue
        picked_indices.append(i)

    # Order bullets in natural document reading order (page, chunk_index, line order)
    picked_indices.sort(
        key=lambda i: (
            int(sources[pool[i][0] - 1].metadata.get("page", 1)),
            int(sources[pool[i][0] - 1].metadata.get("chunk_index", 0)),
            i,
        )
    )

    doc_names = list(dict.fromkeys(str(s.metadata.get("source", "Document")) for s in sources))
    title_str = ", ".join(f"**{n}**" for n in doc_names[:3])
    lines_out = [f"Summary of {title_str}:", ""]
    for i in picked_indices:
        cite_idx, text, _ = pool[i]
        lines_out.append(f"- {text} [{cite_idx}]")
    return "\n".join(lines_out)


def synthesize_extractive_answer(
    query: str,
    sources: list[RetrievedChunk],
    action_hint: str = "",
    embedder: LocalEmbedder | None = None,
) -> str:
    """Instant zero-Ollama, zero-API-key RAG answer engine with semantic line re-ranking & citations."""
    if not sources:
        return (
            "I couldn't find relevant passages in your attached documents to answer that question. "
            "Upload a document or rephrase your question using terms from the file."
        )

    intent = _detect_intent(query, action_hint)

    # 1. Exact factoid match first (name, email, phone, GitHub/LinkedIn, CGPA)
    if intent in ("ask", "explain", "extract"):
        direct = _try_direct_factoid(query, sources)
        if direct and intent != "extract":
            return direct

    # 2. Structured overview summary spanning all retrieved sections
    if intent == "summarize":
        return _summarize_extractive(sources, embedder=embedder)

    # 3. Build fine-grained candidate units (lines, bullets, sentences)
    pool: list[tuple[int, str, str, list[str]]] = []  # (cite_idx, text, src_name, tokens)
    doc_freq: Counter[str] = Counter()

    for idx, src in enumerate(sources, start=1):
        src_name = str(src.metadata.get("source", "Document"))
        for line in _extract_units(src.text):
            if _is_section_header(line) and intent != "extract":
                continue
            toks = tokenize(line, drop_stopwords=True)
            if not toks:
                continue
            pool.append((idx, line, src_name, toks))
            for t in set(toks):
                doc_freq[t] += 1

    if not pool:
        return f"{sources[0].text[:420].strip()} [1]"

    # Cap pool for snappy CPU inference (< 150 ms)
    pool = pool[:90]
    unit_texts = [p[1] for p in pool]

    # Focus query keywords by stripping generic filler words like "person", "thing", "name"
    raw_q_tokens = tokenize(query, drop_stopwords=True)
    specific_q_tokens = [t for t in raw_q_tokens if t not in QUERY_NOISE_WORDS]
    q_tokens = specific_q_tokens if specific_q_tokens else raw_q_tokens
    q_set = set(q_tokens)

    # Semantic similarity using our already-loaded in-process all-MiniLM-L6-v2 ONNX embedder!
    sem_sims = _semantic_scores(query, unit_texts, embedder=embedder)

    n_units = len(pool)
    scored: list[tuple[float, int, str, str, int, float]] = []
    for i, (cite_idx, line, src_name, toks) in enumerate(pool):
        t_set = set(toks)
        # Stem-aware prefix match catches e.g. 'project' <-> 'projects', 'certify' <-> 'certifications'
        exact_hits = len(q_set & t_set)
        stem_hits = sum(
            1
            for qt in q_set
            if qt in t_set or (len(qt) >= 4 and any(tt.startswith(qt[:4]) or qt.startswith(tt[:4]) for tt in t_set if len(tt) >= 4))
        )
        kw_cov = (0.7 * exact_hits + 0.3 * stem_hits) / max(1, len(q_set)) if q_set else 0.0
        tf_idf = sum(math.log(1.0 + n_units / (1.0 + doc_freq[t])) for t in t_set) / max(1.0, math.sqrt(len(toks)))
        sem = float(sem_sims[i])
        chunk_prior = sources[cite_idx - 1].combined_score
        num_bonus = 0.25 if (intent == "extract" and re.search(r"\d", line)) else 0.0
        def_bonus = 0.15 if (intent == "explain" and re.search(r"\b(is|are|refers to|means|built|developed|uses|designed)\b", line.lower())) else 0.0

        if intent == "extract":
            score = 0.45 * sem + 0.35 * tf_idf + 0.30 * kw_cov + 0.20 * chunk_prior + num_bonus
        elif intent == "compare":
            score = 0.50 * sem + 0.55 * kw_cov + 0.25 * tf_idf + 0.20 * chunk_prior
        else:
            # Strong blend of line-level MiniLM cosine + specific keyword match
            score = 1.45 * kw_cov + 1.25 * sem + 0.25 * tf_idf + 0.20 * chunk_prior + def_bonus

        scored.append((score, cite_idx, line, src_name, i, max(kw_cov, sem)))

    scored.sort(key=lambda item: item[0], reverse=True)

    # Deduplicate near-identical lines while keeping useful context
    selected: list[tuple[int, str, str, int, float]] = []
    selected_sets: list[set[str]] = []
    max_items = 7 if intent == "extract" else (6 if intent == "compare" else 4)

    for _, cite_idx, line, src_name, pos, rel_sig in scored:
        s_set = set(tokenize(line, drop_stopwords=True))
        if not s_set:
            continue
        if any((len(s_set & prev) / max(1, len(s_set | prev))) > 0.65 for prev in selected_sets):
            continue
        selected.append((cite_idx, line, src_name, pos, rel_sig))
        selected_sets.append(s_set)
        if len(selected) >= max_items:
            break

    if not selected:
        return f"{sources[0].text[:420].strip()} [1]"

    # Honest refusal if neither semantic line similarity nor keyword overlap matched
    top_rel = selected[0][4]
    if intent == "ask" and top_rel < 0.16:
        return (
            "I couldn't find a direct answer to that in your attached documents. "
            "Check the **Sources & Citations** below or try asking with keywords from the file."
        )

    if intent == "compare":
        grouped: dict[str, list[tuple[int, str]]] = {}
        for cite_idx, line, src_name, _, _ in selected:
            grouped.setdefault(src_name, []).append((cite_idx, line))
        out_lines = ["Key comparison points from your documents:", ""]
        for src_name, items in grouped.items():
            out_lines.append(f"**{src_name}**")
            for cite_idx, line in items:
                out_lines.append(f"- {line} [{cite_idx}]")
            out_lines.append("")
        return "\n".join(out_lines).strip()

    if intent == "extract":
        out_lines = ["Extracted facts and key details:", ""]
        # Include any detected contact/metric highlights cleanly
        direct_email = EMAIL_RE.findall("\n".join(s.text for s in sources))
        if direct_email:
            out_lines.append(f"- **Emails:** {', '.join(dict.fromkeys(direct_email))}")
        direct_gpa = GPA_RE.search("\n".join(s.text for s in sources))
        if direct_gpa:
            out_lines.append(f"- **CGPA/GPA:** {direct_gpa.group(1)}")
        for cite_idx, line, _, _, _ in selected:
            out_lines.append(f"- {line} [{cite_idx}]")
        return "\n".join(out_lines)

    # Direct Answer + concise supporting details
    best_cite, best_line, _, best_pos, _ = selected[0]
    lines_out = [f"**{best_line}** [{best_cite}]"]

    supporting = [item for item in selected[1:] if item[4] >= 0.22][:3]
    # Also add the immediately following line if it gives direct detail/date for a heading/role line
    if not supporting and best_pos + 1 < len(pool) and pool[best_pos + 1][0] == best_cite:
        nxt = pool[best_pos + 1][1]
        if nxt.lower() != best_line.lower():
            supporting.append((best_cite, nxt, pool[best_pos + 1][2], best_pos + 1, 0.5))

    if supporting:
        lines_out.append("")
        lines_out.append("Supporting details:")
        for cite_idx, line, _, _, _ in supporting:
            lines_out.append(f"- {line} [{cite_idx}]")

    return "\n".join(lines_out)
