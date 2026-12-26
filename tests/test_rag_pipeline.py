"""End-to-end automated tests for DocuChat AI's keyless local RAG pipeline."""

from __future__ import annotations

import csv
import shutil
import tempfile
import unittest
from pathlib import Path

import docx
import fitz
import numpy as np
import openpyxl

from rag.chunker import chunk_blocks
from rag.embeddings import LocalEmbedder
from rag.generator import _pick_recommended_model, synthesize_extractive_answer
from rag.parsers import parse_document
from rag.pipeline import RAGPipeline
from rag.retriever import RetrievedChunk, suggest_questions
from rag.storage import LocalStorage


class TestParsersAndChunking(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="rag_test_parse_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_pdf_multipage_and_empty_detection(self) -> None:
        pdf_path = self.tmp / "guide.pdf"
        doc = fitz.open()
        p1 = doc.new_page()
        p1.insert_text((72, 72), "Introduction\nRetrieval-Augmented Generation grounds answers in sources.")
        p2 = doc.new_page()
        p2.insert_text((72, 72), "Vector Search\nChromaDB stores dense 384-dimensional embeddings locally.")
        doc.save(str(pdf_path))
        doc.close()

        parsed = parse_document(pdf_path)
        self.assertEqual(parsed.page_count, 2)
        self.assertEqual(len(parsed.blocks), 2)
        self.assertEqual(parsed.blocks[0].page, 1)
        self.assertEqual(parsed.blocks[1].page, 2)
        self.assertIn("ChromaDB", parsed.blocks[1].text)

        blank_pdf = self.tmp / "scanned.pdf"
        blank = fitz.open()
        blank.new_page()
        blank.save(str(blank_pdf))
        blank.close()
        with self.assertRaisesRegex(ValueError, "no selectable text"):
            parse_document(blank_pdf)

    def test_docx_preserves_headings_and_tables(self) -> None:
        path = self.tmp / "report.docx"
        d = docx.Document()
        d.add_heading("Architecture", level=1)
        d.add_paragraph("All indexing happens locally with zero external API keys.")
        table = d.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "Component"
        table.cell(0, 1).text = "Technology"
        table.cell(1, 0).text = "Vector DB"
        table.cell(1, 1).text = "ChromaDB"
        d.save(str(path))

        parsed = parse_document(path)
        full = "\n".join(b.text for b in parsed.blocks)
        self.assertIn("ChromaDB", full)
        self.assertIn("| Vector DB | ChromaDB |", full)
        self.assertTrue(any(b.section == "Architecture" for b in parsed.blocks))

    def test_csv_and_xlsx_preserve_headers_and_sheets(self) -> None:
        csv_path = self.tmp / "sales.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["Product", "Revenue"])
            w.writerow(["Alpha", "1200"])
            w.writerow(["Beta", "3400"])
        parsed_csv = parse_document(csv_path)
        self.assertIn("Columns: Product | Revenue", parsed_csv.blocks[0].text)
        self.assertIn("Beta | 3400", parsed_csv.blocks[0].text)

        xlsx_path = self.tmp / "metrics.xlsx"
        wb = openpyxl.Workbook()
        ws1 = wb.active
        ws1.title = "Q1"
        ws1.append(["Metric", "Value"])
        ws1.append(["Latency_ms", 42])
        ws2 = wb.create_sheet("Q2")
        ws2.append(["Metric", "Value"])
        ws2.append(["Accuracy", 0.94])
        wb.save(str(xlsx_path))
        wb.close()

        parsed_xlsx = parse_document(xlsx_path)
        self.assertEqual(parsed_xlsx.page_count, 2)
        self.assertTrue(any("Q2" in b.section for b in parsed_xlsx.blocks))
        self.assertTrue(any("0.94" in b.text for b in parsed_xlsx.blocks))

    def test_markdown_sections_and_recursive_chunker(self) -> None:
        md_path = self.tmp / "notes.md"
        long_para = " ".join(f"Sentence number {i} explains semantic search carefully." for i in range(60))
        md_path.write_text(f"# Embeddings\n{long_para}\n\n# Reranking\nBM25 complements dense search.", encoding="utf-8")
        parsed = parse_document(md_path)
        chunks = chunk_blocks(parsed.blocks, file_name="notes.md", chunk_size=400, chunk_overlap=80)
        self.assertGreater(len(chunks), 3)
        self.assertTrue(any(c.section == "Reranking" for c in chunks))
        for c in chunks:
            self.assertIn("[Document: notes.md", c.embed_text)
            self.assertGreater(c.token_estimate, 0)


class TestEmbeddingsAndStorage(unittest.TestCase):
    def test_onnx_semantic_similarity_and_offline_determinism(self) -> None:
        neural = LocalEmbedder(mode="auto", allow_download=False)
        info = neural.info
        self.assertTrue(info.is_neural, "Expected local all-MiniLM-L6-v2 ONNX model to be ready")
        self.assertEqual(info.dimension, 384)

        vecs = np.array(
            neural.embed_texts(
                [
                    "A car is a road vehicle used for transportation.",
                    "Automobiles drive people along highways.",
                    "Quantum entanglement occurs between subatomic particles.",
                ]
            )
        )
        sim_related = float(np.dot(vecs[0], vecs[1]))
        sim_unrelated = float(np.dot(vecs[0], vecs[2]))
        self.assertGreater(sim_related, sim_unrelated + 0.25)

        offline = LocalEmbedder(mode="offline_lexical", allow_download=False)
        v1 = offline.embed_query("distributed consensus raft")
        v2 = offline.embed_query("distributed consensus raft")
        self.assertEqual(v1, v2)

    def test_model_picker_avoids_oversized_models_on_low_ram(self) -> None:
        models = [
            {"name": "qwen2.5-coder:3b", "size_gb": 1.8},
            {"name": "qwen3.5:4b", "size_gb": 3.16},
            {"name": "qwen3.5:9b", "size_gb": 6.14},
        ]
        # On current 7.2 GB laptop, compact model fitting in RAM should be preferred
        picked = _pick_recommended_model(models)
        self.assertEqual(picked, "qwen2.5-coder:3b")

    def test_sqlite_persistence_and_export(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="rag_test_db_"))
        try:
            db = LocalStorage(tmp / "test.db")
            chat = db.create_chat(title="Java Notes")
            db.add_message(chat["id"], "user", "What is encapsulation?")
            db.add_message(
                chat["id"],
                "assistant",
                "Encapsulation hides internal state [1].",
                sources=[{"metadata": {"source": "java.pdf", "page": 3}, "text": "Encapsulation bundles data and methods."}],
            )
            self.assertTrue(db.toggle_chat_bookmark(chat["id"]))
            self.assertEqual(len(db.list_chats(bookmarked_only=True)), 1)
            hits = db.search_history("encapsulation")
            self.assertEqual(len(hits), 2)
            md = db.export_chat_markdown(chat["id"])
            self.assertIn("# Java Notes", md)
            self.assertIn("[1] java.pdf (Page 3)", md)
            db.clear_all()
            self.assertEqual(len(db.list_chats()), 0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestEndToEndPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="rag_test_e2e_"))
        self.pipe = RAGPipeline(
            sqlite_path=self.tmp / "docuchat.db",
            chroma_path=self.tmp / "chroma",
            allow_download=False,
        )
        # Test deterministic extractive mode explicitly (no LLM required)
        self.pipe.update_settings({"generation_mode": "extractive"})

    def tearDown(self) -> None:
        del self.pipe
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_ingest_dedup_hybrid_retrieval_scope_and_delete(self) -> None:
        chat_a = self.pipe.storage.create_chat(title="TCP Chat")
        chat_b = self.pipe.storage.create_chat(title="Python Chat")

        tcp_text = (
            "# Networking Basics\n"
            "TCP (Transmission Control Protocol) is connection-oriented and guarantees reliable, ordered delivery using ACKs and error code ERR-402.\n\n"
            "UDP (User Datagram Protocol) is connectionless, faster, and offers no delivery guarantee, ideal for video streaming."
        ).encode("utf-8")
        py_text = (
            "# Python Notes\n"
            "List comprehensions provide concise syntax for transforming sequences in Python 3.14.\n\n"
            "Decorators wrap functions to extend behavior without modifying source code."
        ).encode("utf-8")

        doc_tcp, reused1 = self.pipe.ingest_bytes(tcp_text, "networking.md", chat_id=chat_a["id"])
        doc_tcp_dup, reused2 = self.pipe.ingest_bytes(tcp_text, "networking.md", chat_id=chat_a["id"])
        doc_py, _ = self.pipe.ingest_bytes(py_text, "python.md", chat_id=chat_b["id"])

        self.assertFalse(reused1)
        self.assertTrue(reused2)
        self.assertEqual(doc_tcp["id"], doc_tcp_dup["id"])

        # Semantic query (different wording) finds TCP/UDP in chat_a
        hits_sem = self.pipe.retrieve("Which protocol ensures packets arrive reliably in order?", chat_id=chat_a["id"])
        self.assertTrue(hits_sem)
        self.assertEqual(hits_sem[0].metadata["source"], "networking.md")

        # Exact identifier query (BM25 strength!)
        hits_kw = self.pipe.retrieve("ERR-402", chat_id=chat_a["id"])
        self.assertTrue(any("ERR-402" in h.text for h in hits_kw))

        # Strict chat isolation: chat_b should NOT retrieve networking.md
        hits_b = self.pipe.retrieve("ERR-402", chat_id=chat_b["id"])
        self.assertTrue(all(h.metadata["source"] != "networking.md" for h in hits_b))

        # Library-wide scope retrieves across both docs
        self.pipe.storage.set_chat_scope(chat_b["id"], "all")
        hits_all = self.pipe.retrieve("ERR-402", chat_id=chat_b["id"])
        self.assertTrue(any(h.metadata["source"] == "networking.md" for h in hits_all))

        # Extractive answer & citations
        ans, sources, meta = self.pipe.answer("Compare TCP and UDP", chat_id=chat_a["id"], action_hint="compare")
        self.assertEqual(meta["backend"], "extractive")
        self.assertIn("networking.md", ans)
        self.assertIn("[1]", ans)
        self.assertTrue(sources)

        # Suggested prompts derived from real sections
        suggestions = self.pipe.get_suggested_prompts(chat_id=chat_a["id"])
        self.assertTrue(any("networking.md" in s or "Networking Basics" in s for s in suggestions))

        # Delete document removes from vector store and detaches from chats
        self.pipe.delete_document(doc_py["id"])
        self.assertEqual(self.pipe.vector_store.count([doc_py["id"]]), 0)
        self.assertNotIn(doc_py["id"], self.pipe.storage.get_chat(chat_b["id"])["doc_ids"])

    def test_extractive_handles_empty_sources(self) -> None:
        # Extractive handles empty sources
        out = synthesize_extractive_answer("Anything?", [])
        self.assertIn("couldn't find", out.lower())

        chunks = [
            RetrievedChunk(
                chunk_id="c1",
                text="Machine learning learns patterns from data.",
                metadata={"source": "ml.txt", "page": 1, "section": "Intro"},
                combined_score=0.9,
            )
        ]
        self.assertTrue(suggest_questions([], [], limit=4))
        ans = synthesize_extractive_answer("What is machine learning?", chunks, action_hint="explain")
        self.assertIn("[1]", ans)

    def test_builtin_local_qa_factoids_and_semantic_rerank(self) -> None:
        resume = (
            "JANE DOE\n"
            "Austin, USA | jane.doe@example.com | +1 555-010-9999\n"
            "B.Tech CSE (AI & ML) | CGPA: 8.86/10\n"
            "LEADERSHIP EXPERIENCE\n"
            "Secretary, ACM Student Chapter, ExampleTech\n"
            "Mar 2026 - Present\n"
            "• Help run flagship programs Launchpad and CodeStorm.\n"
        ).encode("utf-8")
        chat = self.pipe.storage.create_chat(title="Resume Test")
        self.pipe.ingest_bytes(resume, "resume.txt", chat_id=chat["id"])

        ans_name, _, meta = self.pipe.answer("what is the name of the person ?", chat_id=chat["id"])
        self.assertEqual(meta["backend"], "extractive")
        self.assertIn("Jane Doe", ans_name)

        ans_sec, _, _ = self.pipe.answer("the person is secretary of which thing ?", chat_id=chat["id"])
        self.assertIn("ACM Student Chapter", ans_sec)

        ans_email, _, _ = self.pipe.answer("what is the email?", chat_id=chat["id"])
        self.assertIn("jane.doe@example.com", ans_email)

        ans_gpa, _, _ = self.pipe.answer("what is his cgpa?", chat_id=chat["id"])
        self.assertIn("8.86/10", ans_gpa)

        ans_sum, _, _ = self.pipe.answer("Summarize resume.txt", chat_id=chat["id"], action_hint="summarize")
        self.assertIn("[1]", ans_sum)


if __name__ == "__main__":
    unittest.main()
