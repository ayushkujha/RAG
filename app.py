"""DocuChat AI — Keyless Local Retrieval-Augmented Generation (RAG) Web App."""

from __future__ import annotations

import html
import re
import time
from typing import Any

import streamlit as st

from rag.config import MAX_UPLOAD_MB, QUICK_ACTIONS, SUPPORTED_EXTENSIONS
from rag.pipeline import RAGPipeline
from rag.styles import build_css

st.set_page_config(
    page_title="DocuChat AI — Local Document Chat",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------- Singleton Pipeline & Helpers ----------------

@st.cache_resource(show_spinner=False)
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


def _format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024**2:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024**2):.1f} MB"


def _highlight_excerpt(text: str, terms: list[str]) -> str:
    escaped = html.escape(text.strip())
    if not terms:
        return escaped.replace("\n", "<br>")
    safe_terms = [re.escape(t) for t in sorted(set(terms), key=len, reverse=True) if len(t) >= 2]
    if not safe_terms:
        return escaped.replace("\n", "<br>")
    pattern = re.compile(r"\b(" + "|".join(safe_terms) + r")\b", re.IGNORECASE)
    highlighted = pattern.sub(lambda m: f'<mark class="dc-hl">{m.group(0)}</mark>', escaped)
    return highlighted.replace("\n", "<br>")


def _ensure_state(pipe: RAGPipeline) -> None:
    if "page" not in st.session_state:
        st.session_state.page = "home"
    if "active_chat_id" not in st.session_state:
        existing = pipe.storage.list_chats()
        if existing:
            st.session_state.active_chat_id = existing[0]["id"]
        else:
            st.session_state.active_chat_id = pipe.storage.create_chat(title="New Chat")["id"]
    if "ingested_tokens" not in st.session_state:
        st.session_state.ingested_tokens = set()
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "pending_action" not in st.session_state:
        st.session_state.pending_action = ""
    if "confirm_clear" not in st.session_state:
        st.session_state.confirm_clear = False
    if "uploader_nonce" not in st.session_state:
        st.session_state.uploader_nonce = 0


def _get_active_chat(pipe: RAGPipeline) -> dict[str, Any]:
    chat = pipe.storage.get_chat(st.session_state.active_chat_id)
    if chat is None:
        chats = pipe.storage.list_chats()
        chat = chats[0] if chats else pipe.storage.create_chat(title="New Chat")
        st.session_state.active_chat_id = chat["id"]
    return chat


def _start_new_chat(pipe: RAGPipeline, doc_ids: list[str] | None = None) -> dict[str, Any]:
    chat = pipe.storage.create_chat(title="New Chat", doc_ids=doc_ids or [])
    st.session_state.active_chat_id = chat["id"]
    st.session_state.page = "home"
    st.session_state.pending_prompt = None
    st.session_state.pending_action = ""
    return chat


def _ingest_uploaded_files(pipe: RAGPipeline, uploaded_files: list[Any], chat_id: str) -> int:
    added = 0
    if not uploaded_files:
        return added

    to_process = []
    for uf in uploaded_files:
        token = f"{chat_id}:{uf.name}:{uf.size}"
        if token not in st.session_state.ingested_tokens:
            to_process.append((token, uf))

    if not to_process:
        return 0

    with st.status(f"Indexing {len(to_process)} document(s) locally...", expanded=False) as status:
        for token, uf in to_process:
            try:
                record, reused = pipe.ingest_bytes(uf.getvalue(), uf.name, chat_id=chat_id)
                st.session_state.ingested_tokens.add(token)
                added += 1
                chat = pipe.storage.get_chat(chat_id)
                if chat and chat["title"] == "New Chat":
                    stem = record["file_name"].rsplit(".", 1)[0][:36]
                    pipe.storage.rename_chat(chat_id, stem)
                verb = "Linked existing index for" if reused else "Indexed"
                st.write(f"✓ {verb} **{record['file_name']}** ({record['chunk_count']} passages, {record['page_count']} page(s))")
            except Exception as exc:
                st.error(f"Could not index **{uf.name}**: {exc}")
        status.update(
            label=f"Ready — {added} document(s) attached and indexed locally" if added else "Upload completed with errors",
            state="complete" if added else "error",
            expanded=False,
        )
    if added:
        st.toast(f"Attached {added} document(s) — ready to chat!", icon=":material/check_circle:")
    return added


def _render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return
    with st.expander(f"Sources & Citations ({len(sources)})", expanded=False, icon=":material/menu_book:"):
        for idx, src in enumerate(sources, start=1):
            meta = src.get("metadata") or {}
            src_name = html.escape(str(meta.get("source", "Document")))
            page = int(meta.get("page", 1))
            section = str(meta.get("section") or "").strip()
            sec_html = f" · <span>{html.escape(section)}</span>" if section else ""

            combined = float(src.get("combined_score", 0.0))
            v_score = float(src.get("vector_score", 0.0))
            b_score = float(src.get("bm25_score", 0.0))
            terms = list(src.get("match_terms") or [])
            excerpt_html = _highlight_excerpt(str(src.get("text", "")), terms)

            badges = f'<span class="dc-score-badge">Relevance {combined:.0%}</span>'
            if v_score > 0:
                badges += f'<span class="dc-score-badge">Vector {v_score:.2f}</span>'
            if b_score > 0:
                badges += f'<span class="dc-score-badge">BM25 {b_score:.2f}</span>'

            st.markdown(
                f"""
                <div class="dc-cite-card">
                    <div class="dc-cite-head">
                        <span>[{idx}] {src_name} — Page {page}</span>
                        {sec_html}
                        {badges}
                    </div>
                    <div>{excerpt_html}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _run_turn(pipe: RAGPipeline, chat: dict[str, Any], prompt_text: str, action_hint: str = "") -> None:
    clean_prompt = prompt_text.strip()
    if not clean_prompt:
        return

    # Auto-title chat on first message if still generic
    if chat["title"] == "New Chat":
        title_snippet = clean_prompt.replace("\n", " ")[:40]
        if len(clean_prompt) > 40:
            title_snippet += "…"
        pipe.storage.rename_chat(chat["id"], title_snippet)

    history = pipe.storage.get_messages(chat["id"])

    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(clean_prompt)

    with st.chat_message("assistant", avatar=":material/auto_awesome:"):
        t0 = time.perf_counter()
        with st.status("Searching documents with Hybrid Vector + BM25…", expanded=False) as status:
            sources = pipe.retrieve(clean_prompt, chat_id=chat["id"])
            status.update(
                label=f"Retrieved {len(sources)} passage(s)" if sources else "No matching passages found",
                state="complete",
                expanded=False,
            )

        try:
            stream, run_meta = pipe.generate_stream(
                query=clean_prompt,
                sources=sources,
                chat_history=history,
                action_hint=action_hint,
            )
            if run_meta.get("backend") == "ollama":
                model_name = run_meta.get("model", "Ollama")
                # Show visible waiting state until the first streamed token arrives (avoids silent 30-60s blank area)
                placeholder = st.empty()
                collected: list[str] = []
                with st.spinner(f"Generating with Ollama ({model_name}) — CPU inference may take 30–60s…"):
                    for chunk in stream:
                        if not collected:
                            placeholder.markdown(chunk)
                        else:
                            placeholder.markdown("".join(collected) + chunk)
                        collected.append(chunk)
                answer_text = "".join(collected).strip()
            else:
                answer_text = "".join(stream).strip()
                st.markdown(answer_text)

            if not answer_text:
                answer_text = "I couldn't produce an answer from the retrieved passages. Please check **Sources & Citations** below."
                st.markdown(answer_text)
        except Exception as exc:
            run_meta = {"backend": "error", "model": "Local Error", "error": str(exc)}
            answer_text = f"Sorry, something went wrong while answering: `{exc}`"
            st.error(answer_text)

        elapsed = round(time.perf_counter() - t0, 2)
        run_meta["elapsed_s"] = elapsed
        run_meta["source_count"] = len(sources)
        model_label = run_meta.get("model", "Built-in Local RAG")
        st.markdown(
            f'<div class="dc-msg-meta">{html.escape(str(model_label))} · {len(sources)} source(s) · {elapsed}s</div>',
            unsafe_allow_html=True,
        )

        serialized = pipe.serialize_sources(sources)
        _render_sources(serialized)
        # Persist user + assistant pair together so aborted runs never leave dangling unanswered prompts
        pipe.storage.add_message(chat["id"], "user", clean_prompt)
        pipe.storage.add_message(chat["id"], "assistant", answer_text, sources=serialized, meta=run_meta)


# ---------------- Sidebar ----------------

def _render_sidebar(pipe: RAGPipeline, gen_info: dict[str, Any]) -> None:
    nav_items = [
        ("home", "Home", ":material/home:"),
        ("chats", "Chats", ":material/chat_bubble_outline:"),
        ("documents", "Documents", ":material/folder_open:"),
        ("history", "History", ":material/history:"),
        ("bookmarks", "Bookmarks", ":material/bookmark_border:"),
        ("settings", "Settings", ":material/settings:"),
    ]

    with st.sidebar:
        st.markdown(
            """
            <div class="dc-brand">
                <span class="dc-logo-badge">
                    <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"></path>
                        <polyline points="14 2 14 8 20 8"></polyline>
                        <line x1="16" y1="13" x2="8" y2="13"></line>
                        <line x1="16" y1="17" x2="8" y2="17"></line>
                    </svg>
                </span>
                <span class="dc-brand-name">DocuChat AI</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("New Chat", icon=":material/add:", use_container_width=True, key="sidebar_new_chat", type="primary"):
            _start_new_chat(pipe)
            st.rerun()

        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

        for page_id, label, icon in nav_items:
            is_active = st.session_state.page == page_id
            key_prefix = "nav_active_" if is_active else "nav_"
            if st.button(label, icon=icon, key=f"{key_prefix}{page_id}", use_container_width=True):
                st.session_state.page = page_id
                st.rerun()

        st.divider()
        st.markdown('<div class="dc-sidebar-label">Recent Chats</div>', unsafe_allow_html=True)
        chats = [c for c in pipe.storage.list_chats() if c["message_count"] > 0 or c["doc_ids"]][:6]
        if chats:
            for ch in chats:
                is_cur = ch["id"] == st.session_state.active_chat_id and st.session_state.page == "home"
                prefix = "recent_chat_active_" if is_cur else "recent_chat_"
                label = ch["title"][:24] + ("…" if len(ch["title"]) > 24 else "")
                icon = ":material/bookmark:" if ch["bookmarked"] else ":material/chat:"
                if st.button(label, icon=icon, key=f"{prefix}{ch['id']}", use_container_width=True):
                    st.session_state.active_chat_id = ch["id"]
                    st.session_state.page = "home"
                    st.rerun()
        else:
            st.caption("No conversations yet.")

        st.divider()

        # Real engine status + Light/Dark theme switch at the bottom
        dot_cls = "dc-dot-ok"
        status_text = gen_info["label"]
        st.markdown(
            f"""
            <div class="dc-status-pill" style="width:100%; justify-content:center; margin-bottom:10px;">
                <span class="dc-dot {dot_cls}"></span>
                <span style="overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">{html.escape(status_text)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        cur_theme = str(pipe.settings.get("theme", "light"))
        next_label = "Dark Mode" if cur_theme == "light" else "Light Mode"
        next_icon = ":material/dark_mode:" if cur_theme == "light" else ":material/light_mode:"
        if st.button(next_label, icon=next_icon, key="theme_toggle_btn", use_container_width=True):
            pipe.update_settings({"theme": "dark" if cur_theme == "light" else "light"})
            st.rerun()


# ---------------- Top Header Bar ----------------

def _render_topbar(pipe: RAGPipeline, title: str, gen_info: dict[str, Any]) -> None:
    dot_cls = "dc-dot-ok"
    emb_tag = "MiniLM ONNX" if pipe.embedder.info.is_neural else "Lexical"
    col_l, col_r = st.columns([3, 2], vertical_alignment="center")
    with col_l:
        st.markdown(
            f'<div style="font-size:18px; font-weight:700; letter-spacing:-0.02em; color:var(--text-primary);">{html.escape(title)}</div>',
            unsafe_allow_html=True,
        )
    with col_r:
        st.markdown(
            f"""
            <div style="display:flex; justify-content:flex-end; align-items:center; gap:8px;">
                <span class="dc-status-pill">
                    <span class="dc-dot {dot_cls}"></span>
                    {html.escape(gen_info['label'])} · {html.escape(emb_tag)}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------- Home / Chat Workspace ----------------

def _render_home(pipe: RAGPipeline, gen_info: dict[str, Any]) -> None:
    chat = _get_active_chat(pipe)
    messages = pipe.storage.get_messages(chat["id"])
    all_docs = {d["id"]: d for d in pipe.storage.list_documents()}
    attached_docs = [all_docs[did] for did in chat["doc_ids"] if did in all_docs]

    _render_topbar(pipe, "DocuChat AI" if not messages else chat["title"], gen_info)

    # ---- Empty Landing State (exact hierarchy from design guidelines) ----
    if not messages:
        st.markdown(
            """
            <div class="dc-hero">
                <div class="dc-greeting">Hello there!</div>
                <h1 class="dc-headline">Chat with your documents, smarter.</h1>
                <p class="dc-subhead">Upload your PDF, Word, Excel, CSV or text document and start asking. Runs 100% locally with no API key required.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Hero Upload Card actually wrapping the real file_uploader
        with st.container(key="upload_hero_card"):
            st.markdown(
                f"""
                <div class="dc-upload-meta">
                    <span class="dc-upload-title">Upload Document</span>
                    <span class="dc-upload-hint">{', '.join(e.upper() for e in SUPPORTED_EXTENSIONS)} · Max {MAX_UPLOAD_MB} MB</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            dropped = st.file_uploader(
                "Drag and drop files here or browse from your computer",
                type=list(SUPPORTED_EXTENSIONS),
                accept_multiple_files=True,
                label_visibility="collapsed",
                key=f"hero_uploader_{chat['id']}_{st.session_state.uploader_nonce}",
            )
            if dropped:
                added = _ingest_uploaded_files(pipe, dropped, chat["id"])
                if added:
                    st.session_state.uploader_nonce += 1
                    st.rerun()

        # Attached document pills (if already uploaded in this empty chat)
        if attached_docs:
            pills_html = "".join(
                f'<span class="dc-doc-pill">📄 {html.escape(d["file_name"])} · {d["chunk_count"]} passages</span>'
                for d in attached_docs
            )
            st.markdown(f'<div class="dc-pill-row">{pills_html}</div>', unsafe_allow_html=True)

        # Quick Action Chips
        st.markdown('<div class="dc-section-label">⚡ Quick Actions</div>', unsafe_allow_html=True)
        qa_cols = st.columns(len(QUICK_ACTIONS))
        for col, action in zip(qa_cols, QUICK_ACTIONS):
            with col:
                if st.button(
                    action["label"],
                    icon=action["icon"],
                    key=f"qa_{action['id']}",
                    use_container_width=True,
                ):
                    st.session_state.pending_prompt = action["prompt"]
                    st.session_state.pending_action = action["id"]
                    st.rerun()

        # Suggested Prompts ("Try asking")
        suggestions = pipe.get_suggested_prompts(chat_id=chat["id"], limit=4)
        st.markdown('<div class="dc-section-label">💡 Try asking</div>', unsafe_allow_html=True)
        sug_cols = st.columns(len(suggestions))
        for idx, (col, text) in enumerate(zip(sug_cols, suggestions)):
            with col:
                short = text if len(text) <= 44 else text[:43] + "…"
                if st.button(short, key=f"sug_{idx}", use_container_width=True, help=text):
                    st.session_state.pending_prompt = text
                    st.session_state.pending_action = ""
                    st.rerun()

        emb_label = "all-MiniLM-L6-v2 (ONNX)" if pipe.embedder.info.is_neural else "deterministic lexical hash"
        st.markdown(
            f'<div class="dc-footer">Processed locally on your device · No API key required · Embeddings: {html.escape(emb_label)} · Stored in local SQLite &amp; ChromaDB</div>',
            unsafe_allow_html=True,
        )

    # ---- Active Conversation View (Upload collapses into slim bar) ----
    else:
        bar_c1, bar_c2, bar_c3, bar_c4 = st.columns([4, 1.4, 1, 1], vertical_alignment="center")
        with bar_c1:
            if attached_docs:
                pills_html = "".join(
                    f'<span class="dc-doc-pill">📄 {html.escape(d["file_name"])}</span>'
                    for d in attached_docs[:4]
                )
                extra = f'<span class="dc-doc-pill">+{len(attached_docs) - 4} more</span>' if len(attached_docs) > 4 else ""
                st.markdown(f'<div class="dc-pill-row">{pills_html}{extra}</div>', unsafe_allow_html=True)
            else:
                st.caption("No documents attached to this chat (searching library if switched to All Docs).")
        with bar_c2:
            scope_choice = st.selectbox(
                "Scope",
                options=["chat", "all"],
                format_func=lambda v: "This chat" if v == "chat" else "All docs",
                index=0 if chat["scope"] == "chat" else 1,
                label_visibility="collapsed",
                key=f"scope_{chat['id']}",
            )
            if scope_choice != chat["scope"]:
                pipe.storage.set_chat_scope(chat["id"], scope_choice)
                st.rerun()
        with bar_c3:
            bm_icon = ":material/bookmark:" if chat["bookmarked"] else ":material/bookmark_border:"
            if st.button("Save", icon=bm_icon, key=f"bm_chat_{chat['id']}", use_container_width=True):
                pipe.storage.toggle_chat_bookmark(chat["id"])
                st.rerun()
        with bar_c4:
            md_export = pipe.storage.export_chat_markdown(chat["id"])
            st.download_button(
                "Export",
                data=md_export,
                file_name=f"{re.sub(r'[^a-zA-Z0-9_-]+', '_', chat['title'])[:40] or 'chat'}.md",
                mime="text/markdown",
                icon=":material/download:",
                use_container_width=True,
                key=f"exp_chat_{chat['id']}",
            )

        for msg in messages:
            avatar = ":material/person:" if msg["role"] == "user" else ":material/auto_awesome:"
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    meta = msg.get("meta") or {}
                    model_lbl = meta.get("model")
                    if model_lbl:
                        elapsed_s = meta.get("elapsed_s", "")
                        src_cnt = meta.get("source_count", len(msg.get("sources") or []))
                        time_part = f" · {elapsed_s}s" if elapsed_s != "" else ""
                        st.markdown(
                            f'<div class="dc-msg-meta">{html.escape(str(model_lbl))} · {src_cnt} source(s){time_part}</div>',
                            unsafe_allow_html=True,
                        )
                    _render_sources(msg.get("sources") or [])

    # ---- Single Unified Chat Input (built-in file upload!) ----
    submission = st.chat_input(
        placeholder="Ask anything about your documents…",
        accept_file="multiple",
        file_type=list(SUPPORTED_EXTENSIONS),
        max_upload_size=MAX_UPLOAD_MB,
        key=f"unified_chat_input_{chat['id']}",
    )

    if submission:
        if isinstance(submission, str):
            text_val = submission
            inline_files: list[Any] = []
        else:
            text_val = getattr(submission, "text", "") or ""
            inline_files = list(getattr(submission, "files", None) or [])

        if inline_files:
            _ingest_uploaded_files(pipe, inline_files, chat["id"])
            # Refresh chat reference with newly attached docs
            chat = _get_active_chat(pipe)

        if text_val.strip():
            _run_turn(pipe, chat, text_val)
            st.rerun()
        elif inline_files:
            st.rerun()

    # Execute queued prompt from Quick Action or Suggested Prompt chip
    if st.session_state.pending_prompt:
        queued = st.session_state.pending_prompt
        queued_action = st.session_state.pending_action
        st.session_state.pending_prompt = None
        st.session_state.pending_action = ""
        chat = _get_active_chat(pipe)
        _run_turn(pipe, chat, queued, action_hint=queued_action)
        st.rerun()


# ---------------- Chats Page ----------------

def _render_chats(pipe: RAGPipeline, gen_info: dict[str, Any]) -> None:
    _render_topbar(pipe, "Chats", gen_info)
    query = st.text_input("Search chats", placeholder="Filter conversations by title…", key="chats_search")
    chats = pipe.storage.list_chats()
    if query.strip():
        q = query.strip().lower()
        chats = [c for c in chats if q in c["title"].lower()]

    if not chats:
        st.info("No conversations match your filter yet. Click **New Chat** in the sidebar to begin.")
        return

    all_docs = {d["id"]: d["file_name"] for d in pipe.storage.list_documents()}
    for ch in chats:
        with st.container(key=f"glass_card_chat_{ch['id']}"):
            c1, c2, c3, c4 = st.columns([4, 1, 1, 1], vertical_alignment="center")
            with c1:
                doc_names = [all_docs[d] for d in ch["doc_ids"] if d in all_docs]
                doc_line = ", ".join(doc_names[:3]) + (f" +{len(doc_names)-3}" if len(doc_names) > 3 else "") if doc_names else "No files attached"
                st.markdown(f"**{ch['title']}**")
                st.caption(f"{ch['message_count']} message(s) · {doc_line} · Updated {ch['updated_at'][:16].replace('T', ' ')} UTC")
            with c2:
                if st.button("Open", key=f"open_chat_{ch['id']}", use_container_width=True, type="primary"):
                    st.session_state.active_chat_id = ch["id"]
                    st.session_state.page = "home"
                    st.rerun()
            with c3:
                bm_icon = ":material/bookmark:" if ch["bookmarked"] else ":material/bookmark_border:"
                if st.button("Save", icon=bm_icon, key=f"chats_bm_{ch['id']}", use_container_width=True):
                    pipe.storage.toggle_chat_bookmark(ch["id"])
                    st.rerun()
            with c4:
                if st.button("Delete", icon=":material/delete:", key=f"chats_del_{ch['id']}", use_container_width=True):
                    pipe.storage.delete_chat(ch["id"])
                    if st.session_state.active_chat_id == ch["id"]:
                        remaining = pipe.storage.list_chats()
                        st.session_state.active_chat_id = remaining[0]["id"] if remaining else pipe.storage.create_chat()["id"]
                    st.rerun()


# ---------------- Documents Library Page ----------------

def _render_documents(pipe: RAGPipeline, gen_info: dict[str, Any]) -> None:
    _render_topbar(pipe, "Documents", gen_info)
    chat = _get_active_chat(pipe)

    with st.container(key="upload_hero_card"):
        st.markdown(
            f"""
            <div class="dc-upload-meta">
                <span class="dc-upload-title">Add to Document Library</span>
                <span class="dc-upload-hint">{', '.join(e.upper() for e in SUPPORTED_EXTENSIONS)} · Max {MAX_UPLOAD_MB} MB</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        dropped = st.file_uploader(
            "Upload documents to index into your local vector store",
            type=list(SUPPORTED_EXTENSIONS),
            accept_multiple_files=True,
            label_visibility="collapsed",
            key=f"lib_uploader_{st.session_state.uploader_nonce}",
        )
        if dropped:
            added = _ingest_uploaded_files(pipe, dropped, chat["id"])
            if added:
                st.session_state.uploader_nonce += 1
                st.rerun()

    docs = pipe.storage.list_documents()
    total_chunks = sum(d["chunk_count"] for d in docs)
    total_words = sum(d["word_count"] for d in docs)
    st.markdown(
        f"""
        <div class="dc-stat-grid">
            <div class="dc-stat-box"><div class="dc-stat-val">{len(docs)}</div><div class="dc-stat-lbl">Indexed Documents</div></div>
            <div class="dc-stat-box"><div class="dc-stat-val">{total_chunks:,}</div><div class="dc-stat-lbl">Vector Passages</div></div>
            <div class="dc-stat-box"><div class="dc-stat-val">{total_words:,}</div><div class="dc-stat-lbl">Total Words</div></div>
            <div class="dc-stat-box"><div class="dc-stat-val">{html.escape('384d' if pipe.embedder.info.dimension == 384 else f'{pipe.embedder.info.dimension}d')}</div><div class="dc-stat-lbl">{html.escape('MiniLM ONNX' if pipe.embedder.info.is_neural else 'Lexical Hash')}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not docs:
        st.info("Your local library is empty. Upload any PDF, DOCX, XLSX, CSV, TXT, or MD file above.")
        return

    for doc in docs:
        in_chat = doc["id"] in chat["doc_ids"]
        with st.container(key=f"glass_card_doc_{doc['id']}"):
            c1, c2, c3, c4 = st.columns([4, 1.3, 1, 1], vertical_alignment="center")
            with c1:
                st.markdown(f"**{doc['file_name']}** `{doc['file_type'].upper()}`")
                st.caption(
                    f"{_format_bytes(doc['size_bytes'])} · {doc['page_count']} page(s) · "
                    f"{doc['word_count']:,} words · {doc['chunk_count']} chunk(s)"
                )
            with c2:
                if in_chat:
                    if st.button("Attached", icon=":material/check:", key=f"det_{doc['id']}", use_container_width=True):
                        pipe.storage.detach_document_from_chat(chat["id"], doc["id"])
                        st.rerun()
                else:
                    if st.button("Attach", icon=":material/add:", key=f"att_{doc['id']}", use_container_width=True, type="primary"):
                        pipe.storage.attach_document_to_chat(chat["id"], doc["id"])
                        st.rerun()
            with c3:
                bm_icon = ":material/bookmark:" if doc["bookmarked"] else ":material/bookmark_border:"
                if st.button("Save", icon=bm_icon, key=f"doc_bm_{doc['id']}", use_container_width=True):
                    pipe.storage.toggle_document_bookmark(doc["id"])
                    st.rerun()
            with c4:
                if st.button("Delete", icon=":material/delete:", key=f"doc_del_{doc['id']}", use_container_width=True):
                    pipe.delete_document(doc["id"])
                    st.rerun()
            with st.expander("Preview extracted text", expanded=False):
                st.text(doc["preview_text"][:1000] or "No preview available.")


# ---------------- History Page ----------------

def _render_history(pipe: RAGPipeline, gen_info: dict[str, Any]) -> None:
    _render_topbar(pipe, "History", gen_info)
    q = st.text_input("Search message history", placeholder="Search past questions and answers…", key="history_search")
    entries = pipe.storage.search_history(query=q, limit=60)
    if not entries:
        st.info("No history entries found yet.")
        return

    for item in entries:
        with st.container(key=f"glass_card_hist_{item['id']}"):
            c1, c2 = st.columns([5, 1.2], vertical_alignment="center")
            with c1:
                role_label = "You" if item["role"] == "user" else "DocuChat AI"
                st.caption(f"{role_label} · **{item['chat_title']}** · {item['created_at'][:16].replace('T', ' ')} UTC")
                snippet = item["content"][:280] + ("…" if len(item["content"]) > 280 else "")
                st.markdown(snippet)
            with c2:
                if st.button("Open chat", key=f"hist_open_{item['id']}", use_container_width=True):
                    st.session_state.active_chat_id = item["chat_id"]
                    st.session_state.page = "home"
                    st.rerun()


# ---------------- Bookmarks Page ----------------

def _render_bookmarks(pipe: RAGPipeline, gen_info: dict[str, Any]) -> None:
    _render_topbar(pipe, "Bookmarks", gen_info)
    bm_chats = pipe.storage.list_chats(bookmarked_only=True)
    bm_docs = pipe.storage.list_documents(bookmarked_only=True)

    st.markdown('<div class="dc-section-label">Saved Chats</div>', unsafe_allow_html=True)
    if not bm_chats:
        st.caption("No bookmarked chats yet. Click Save on any conversation to pin it here.")
    else:
        for ch in bm_chats:
            with st.container(key=f"glass_card_bmchat_{ch['id']}"):
                c1, c2, c3 = st.columns([4, 1, 1], vertical_alignment="center")
                with c1:
                    st.markdown(f"**{ch['title']}**")
                    st.caption(f"{ch['message_count']} message(s)")
                with c2:
                    if st.button("Open", key=f"bm_open_{ch['id']}", use_container_width=True, type="primary"):
                        st.session_state.active_chat_id = ch["id"]
                        st.session_state.page = "home"
                        st.rerun()
                with c3:
                    if st.button("Unpin", key=f"bm_unpin_{ch['id']}", use_container_width=True):
                        pipe.storage.toggle_chat_bookmark(ch["id"])
                        st.rerun()

    st.markdown('<div class="dc-section-label">Saved Documents</div>', unsafe_allow_html=True)
    if not bm_docs:
        st.caption("No bookmarked documents yet. Save any file from the Documents tab.")
    else:
        for doc in bm_docs:
            with st.container(key=f"glass_card_bmdoc_{doc['id']}"):
                c1, c2, c3 = st.columns([4, 1.3, 1], vertical_alignment="center")
                with c1:
                    st.markdown(f"**{doc['file_name']}** `{doc['file_type'].upper()}`")
                    st.caption(f"{doc['page_count']} page(s) · {doc['chunk_count']} chunk(s)")
                with c2:
                    if st.button("New Chat", key=f"bmdoc_chat_{doc['id']}", use_container_width=True, type="primary"):
                        _start_new_chat(pipe, doc_ids=[doc["id"]])
                        st.rerun()
                with c3:
                    if st.button("Unpin", key=f"bmdoc_unpin_{doc['id']}", use_container_width=True):
                        pipe.storage.toggle_document_bookmark(doc["id"])
                        st.rerun()


# ---------------- Settings Page ----------------

def _render_settings(pipe: RAGPipeline, gen_info: dict[str, Any]) -> None:
    _render_topbar(pipe, "Settings", gen_info)
    status = pipe.get_system_status(force_refresh=False)
    ollama = gen_info["ollama"]
    emb = status["embedding"]

    st.markdown(
        f"""
        <div class="dc-stat-grid">
            <div class="dc-stat-box"><div class="dc-stat-val">{'Online' if ollama.available else 'Offline'}</div><div class="dc-stat-lbl">Local Ollama Server</div></div>
            <div class="dc-stat-box"><div class="dc-stat-val">{status['document_count']}</div><div class="dc-stat-lbl">Indexed Documents</div></div>
            <div class="dc-stat-box"><div class="dc-stat-val">{status['chunk_count']}</div><div class="dc-stat-lbl">ChromaDB Chunks</div></div>
            <div class="dc-stat-box"><div class="dc-stat-val">{status['chat_count']}</div><div class="dc-stat-lbl">Saved Chats</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Generation Engine Card
    with st.container(key="glass_card_settings_llm"):
        st.subheader("Answer Engine (No API Key Required)")
        st.caption(
            "Default is **Built-in Local RAG** — instant (<0.3s), zero Ollama, zero external models or API keys. "
            "Optionally enable Ollama below if you prefer generative prose (~30–60s/answer on CPU without a GPU)."
        )

        col_h1, col_h2 = st.columns([4, 1], vertical_alignment="bottom")
        with col_h1:
            host = st.text_input("Optional Ollama Host URL", value=str(pipe.settings.get("ollama_host", "http://127.0.0.1:11434")))
        with col_h2:
            if st.button("Refresh", icon=":material/refresh:", key="refresh_ollama", use_container_width=True):
                pipe.update_settings({"ollama_host": host.strip() or "http://127.0.0.1:11434"})
                pipe.get_ollama_status(force_refresh=True)
                st.rerun()

        cur_gen_mode = str(pipe.settings.get("generation_mode", "extractive"))
        gen_options = ["extractive", "ollama", "auto"]
        gen_mode = st.selectbox(
            "Answer Engine Mode",
            options=gen_options,
            format_func=lambda v: {
                "extractive": "Built-in Local RAG (default — instant, no Ollama)",
                "ollama": "Ollama Local LLM (optional — slower on CPU)",
                "auto": "Auto (Ollama if running, else Built-in Local RAG)",
            }[v],
            index=gen_options.index(cur_gen_mode) if cur_gen_mode in gen_options else 0,
        )

        model_choice = str(pipe.settings.get("ollama_model", "auto"))
        if ollama.available and ollama.models:
            names = ["auto"] + [str(m["name"]) for m in ollama.models]
            size_map = {str(m["name"]): f"{m['size_gb']} GB" for m in ollama.models}
            model_choice = st.selectbox(
                "Local Ollama Model",
                options=names,
                format_func=lambda v: f"Auto ({ollama.recommended_model})" if v == "auto" else f"{v} ({size_map.get(v, '')})",
                index=names.index(model_choice) if model_choice in names else 0,
            )
        else:
            st.info("Ollama is not reachable on this host right now — DocuChat AI will use **Extractive RAG** automatically.")

        c_t1, c_t2, c_t3 = st.columns(3)
        with c_t1:
            temperature = st.slider("Temperature", 0.0, 1.0, float(pipe.settings.get("temperature", 0.15)), 0.05)
        with c_t2:
            max_tokens = st.slider("Max tokens", 256, 2048, int(pipe.settings.get("max_output_tokens", 768)), 64)
        with c_t3:
            deep_think = st.toggle("Deep Think (Qwen3/R1)", value=bool(pipe.settings.get("deep_think", False)))

        if st.button("Save Generation Settings", type="primary", key="save_gen_settings"):
            pipe.update_settings(
                {
                    "ollama_host": host.strip() or "http://127.0.0.1:11434",
                    "generation_mode": gen_mode,
                    "ollama_model": model_choice,
                    "temperature": temperature,
                    "max_output_tokens": max_tokens,
                    "deep_think": deep_think,
                }
            )
            st.success("Generation settings saved.")
            st.rerun()

    # Retrieval & Embeddings Card
    with st.container(key="glass_card_settings_rag"):
        st.subheader("Embeddings & Hybrid Retrieval")
        st.markdown(
            f"**Active Embedding Model:** `{emb['model_name']}` ({emb['dimension']}d) · "
            f"**Collection:** `{status['collection_name']}`"
        )
        st.caption(emb["note"])

        r1, r2 = st.columns(2)
        with r1:
            top_k = st.slider("Top-K retrieved passages", 2, 12, int(pipe.settings.get("top_k", 5)))
            hybrid_alpha = st.slider(
                "Vector vs BM25 weight (α)",
                0.0,
                1.0,
                float(pipe.settings.get("hybrid_alpha", 0.65)),
                0.05,
                help="0.0 = pure BM25 keyword search, 1.0 = pure dense semantic vector search.",
            )
        with r2:
            chunk_size = st.slider("Chunk size (characters, new uploads)", 400, 1800, int(pipe.settings.get("chunk_size", 900)), 50)
            chunk_overlap = st.slider("Chunk overlap (characters)", 50, 450, int(pipe.settings.get("chunk_overlap", 180)), 10)
        use_mmr = st.toggle("MMR diversity filtering (avoid duplicate passages)", value=bool(pipe.settings.get("use_mmr", True)))

        if st.button("Save Retrieval Settings", type="primary", key="save_rag_settings"):
            pipe.update_settings(
                {
                    "top_k": top_k,
                    "hybrid_alpha": hybrid_alpha,
                    "chunk_size": chunk_size,
                    "chunk_overlap": chunk_overlap,
                    "use_mmr": use_mmr,
                }
            )
            st.success("Retrieval settings saved.")
            st.rerun()

    # Danger Zone — lives exclusively inside Settings (not on the sidebar)
    with st.container(key="glass_card_settings_danger"):
        st.subheader("Data & Privacy")
        st.caption(
            "All documents, vector embeddings, and chat histories are stored locally on your machine "
            "(SQLite `data/docuchat.db` + ChromaDB `chroma_db/`). Nothing is sent to third-party APIs."
        )
        confirm = st.checkbox(
            "I understand this permanently deletes all indexed documents, vectors, and chat history.",
            key="clear_data_confirm_chk",
        )
        if st.button("Clear All Local Data", icon=":material/delete_forever:", disabled=not confirm, key="clear_all_btn"):
            pipe.clear_all_data(preserve_settings=True)
            st.session_state.ingested_tokens.clear()
            st.session_state.active_chat_id = pipe.storage.create_chat(title="New Chat")["id"]
            st.session_state.page = "home"
            st.success("All local documents, embeddings, and chat histories were deleted.")
            st.rerun()


# ---------------- Main Entrypoint ----------------

def main() -> None:
    pipe = get_pipeline()
    _ensure_state(pipe)
    theme = str(pipe.settings.get("theme", "light"))
    st.markdown(build_css(theme), unsafe_allow_html=True)

    gen_info = pipe.get_active_generation_info()
    _render_sidebar(pipe, gen_info)

    page = st.session_state.page
    if page == "home":
        _render_home(pipe, gen_info)
    elif page == "chats":
        _render_chats(pipe, gen_info)
    elif page == "documents":
        _render_documents(pipe, gen_info)
    elif page == "history":
        _render_history(pipe, gen_info)
    elif page == "bookmarks":
        _render_bookmarks(pipe, gen_info)
    elif page == "settings":
        _render_settings(pipe, gen_info)
    else:
        _render_home(pipe, gen_info)


if __name__ == "__main__":
    main()
