# DocuChat AI — Keyless Local RAG

A complete, end-to-end **Retrieval-Augmented Generation (RAG)** web application that runs **100% locally with zero API keys required**.

## Architecture

```
Upload (PDF / DOCX / XLSX / CSV / TXT / MD)
        │
        ▼
Structure-Aware Parsers (PyMuPDF, pypdf, python-docx + tables, openpyxl, CSV)
        │
        ▼
Recursive Chunker (page & section metadata + overlap)
        │
        ▼
Local Neural Embeddings (all-MiniLM-L6-v2 via ONNX Runtime, 384d)
  ↳ deterministic BLAKE2b lexical fallback if air-gapped
        │
        ▼
Persistent Vector Store (ChromaDB) + Metadata Store (SQLite)
        │
        ▼
Hybrid Retriever: Dense Cosine + Okapi BM25 → RRF → MMR Diversity
        │
        ▼
Grounded Answer Engine (no API key, no Ollama required by default):
  • Built-in Local RAG (default, <0.3s): direct factoid extraction + in-process MiniLM line re-ranking + centroid summarization + inline [1] citations
  • Optional Ollama Local LLM (opt-in in Settings for fluent generative phrasing)
```

## Key Features

- **Zero API keys**: Works out of the box with local `all-MiniLM-L6-v2` ONNX embeddings, ChromaDB, SQLite, and auto-detected Ollama (or built-in Extractive RAG when Ollama isn't running).
- **Multi-format parsing**: PDF (with scanned-image detection), Word (`.docx` including tables & headings), Excel (`.xlsx`/`.xls` multi-sheet), CSV (header-preserving), Markdown, and plain text.
- **Hybrid retrieval + transparency**: Combines dense semantic vectors with Okapi BM25 via Reciprocal Rank Fusion (RRF) and MMR diversity filtering. Every answer shows expandable citation cards with page number, section, Vector/BM25/Relevance badges, and highlighted matching terms.
- **Persistent workspace**: Conversations, attached documents, bookmarks, message history search, Markdown export, and settings persist across restarts in local SQLite (`data/docuchat.db`) and ChromaDB (`chroma_db/`).
- **Content deduplication & scoping**: Re-uploading identical files reuses the existing vector index without duplication; each chat searches its own attached documents or all library documents on demand.
- **Polished interface**: Light pastel glass theme (default) and Dark Mode toggle, instant auto-indexing on file drop, unified chat input with built-in file attachment, quick action chips, and document-derived suggested prompts.

## Project Structure

```
app.py                    # Streamlit web application (Home, Chats, Documents, History, Bookmarks, Settings)
rag/
  config.py               # Paths, supported formats, default settings, quick actions
  parsers.py              # PDF, DOCX, XLSX, CSV, TXT, MD parsers
  chunker.py              # Recursive structure-aware chunker
  embeddings.py           # ONNX all-MiniLM-L6-v2, optional Ollama embed, deterministic fallback
  vector_store.py         # Versioned persistent ChromaDB wrapper
  retriever.py            # Okapi BM25 + dense cosine + RRF + MMR + prompt suggestions
  generator.py            # Local Ollama streaming client + extractive RAG synthesizer
  storage.py              # SQLite persistence & Markdown exporter
  pipeline.py             # Unified end-to-end RAGPipeline facade
  styles.py               # Light & dark glassmorphism CSS design system
tests/
  test_rag_pipeline.py    # Automated end-to-end tests
```

## Quick Start

1. **Install dependencies:**
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\pip install -r requirements.txt
   # macOS/Linux:
   .venv/bin/pip install -r requirements.txt
   ```

2. **(Optional) Install & start Ollama for fluent local LLM answers:**
   ```bash
   ollama pull qwen2.5:3b   # or any compact local model
   ```
   DocuChat AI auto-detects running Ollama models and recommends one that fits your system RAM. Without Ollama, it runs cleanly in **Extractive RAG** mode.

3. **Launch the app:**
   ```bash
   # Windows:
   .venv\Scripts\streamlit run app.py
   # macOS/Linux:
   .venv/bin/streamlit run app.py
   ```
   Open `http://localhost:8501`.

4. **Run tests:**
   ```bash
   .venv\Scripts\python -m unittest discover -s tests -v
   ```

## Privacy Note

All parsing, embedding, indexing, retrieval, and chat history storage happen locally on disk (`data/docuchat.db` and `chroma_db/`). No documents or prompts are sent to third-party APIs. You can permanently clear all stored data anytime under **Settings → Data & Privacy**.
