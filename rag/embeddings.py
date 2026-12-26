"""Keyless local embedding backends: ONNX all-MiniLM-L6-v2, Ollama, and deterministic fallback."""

from __future__ import annotations

import hashlib
import os
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import httpx
import numpy as np

MINILM_URL = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
MINILM_SHA256 = "913d7300ceae3b2dbc2c50d1de4baacab4be7b9380491c27fab7418616a16ec3"
MINILM_CACHE_DIR = Path.home() / ".cache" / "chroma" / "onnx_models" / "all-MiniLM-L6-v2"
MINILM_REQUIRED_FILES = (
    "config.json",
    "model.onnx",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.txt",
)
TOKEN_RE = re.compile(r"[a-z0-9]+")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            digest.update(block)
    return digest.hexdigest().lower()


def _minilm_extracted_ready() -> bool:
    extracted = MINILM_CACHE_DIR / "onnx"
    return all((extracted / fname).exists() for fname in MINILM_REQUIRED_FILES)


def ensure_minilm_model(timeout_seconds: float = 120.0) -> bool:
    """Download and verify all-MiniLM-L6-v2 ONNX archive if missing (atomic write)."""
    if _minilm_extracted_ready():
        return True

    MINILM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    archive = MINILM_CACHE_DIR / "onnx.tar.gz"
    part = MINILM_CACHE_DIR / "onnx.tar.gz.part"

    if not archive.exists() or _sha256_file(archive) != MINILM_SHA256:
        try:
            with httpx.stream(
                "GET",
                MINILM_URL,
                follow_redirects=True,
                timeout=httpx.Timeout(connect=15.0, read=timeout_seconds, write=30.0, pool=15.0),
            ) as resp:
                resp.raise_for_status()
                with part.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        if chunk:
                            fh.write(chunk)
            if _sha256_file(part) != MINILM_SHA256:
                part.unlink(missing_ok=True)
                return False
            os.replace(part, archive)
        except Exception:
            part.unlink(missing_ok=True)
            return False

    try:
        with tarfile.open(archive, mode="r:gz") as tar:
            tar.extractall(path=MINILM_CACHE_DIR, filter="data")
    except Exception:
        archive.unlink(missing_ok=True)
        return False

    return _minilm_extracted_ready()


@dataclass(frozen=True, slots=True)
class EmbeddingInfo:
    """Metadata describing the active embedding engine."""

    backend: str  # onnx_minilm | ollama | offline_lexical
    model_name: str
    dimension: int
    collection_tag: str
    is_neural: bool
    note: str


class LocalEmbedder:
    """Provides dense neural embeddings without any API key, with deterministic fallback."""

    def __init__(
        self,
        mode: str = "auto",
        ollama_host: str = "http://127.0.0.1:11434",
        ollama_embed_model: str = "",
        allow_download: bool = True,
    ) -> None:
        self.mode = mode
        self.ollama_host = ollama_host.rstrip("/")
        self.ollama_embed_model = ollama_embed_model
        self.allow_download = allow_download

        self._ort_session = None
        self._tokenizer = None
        self._info: EmbeddingInfo | None = None

    def _init_onnx(self) -> bool:
        try:
            if not _minilm_extracted_ready():
                if not self.allow_download or not ensure_minilm_model():
                    return False

            import onnxruntime as ort
            from tokenizers import Tokenizer

            model_dir = MINILM_CACHE_DIR / "onnx"
            tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
            tokenizer.enable_truncation(max_length=256)
            tokenizer.enable_padding(pad_id=0, pad_token="[PAD]", length=None)

            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            session = ort.InferenceSession(
                str(model_dir / "model.onnx"),
                providers=["CPUExecutionProvider"],
                sess_options=opts,
            )

            self._tokenizer = tokenizer
            self._ort_session = session
            self._info = EmbeddingInfo(
                backend="onnx_minilm",
                model_name="all-MiniLM-L6-v2 (ONNX)",
                dimension=384,
                collection_tag="minilm384",
                is_neural=True,
                note="Local neural transformer embeddings via ONNX Runtime (zero API key).",
            )
            return True
        except Exception:
            return False

    def _embed_onnx(self, texts: Sequence[str], batch_size: int = 32) -> list[list[float]]:
        assert self._tokenizer is not None and self._ort_session is not None
        input_names = {inp.name for inp in self._ort_session.get_inputs()}
        all_vectors: list[list[float]] = []

        for start in range(0, len(texts), batch_size):
            batch = [t if t.strip() else " " for t in texts[start : start + batch_size]]
            encodings = self._tokenizer.encode_batch(batch)
            input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
            attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)

            feeds = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "token_type_ids" in input_names:
                feeds["token_type_ids"] = np.array([e.type_ids for e in encodings], dtype=np.int64)

            token_embeddings = self._ort_session.run(None, feeds)[0]
            mask_expanded = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
            summed = np.sum(token_embeddings * mask_expanded, axis=1)
            counts = np.clip(mask_expanded.sum(axis=1), a_min=1e-9, a_max=None)
            pooled = summed / counts

            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            normalized = pooled / np.clip(norms, a_min=1e-12, a_max=None)
            all_vectors.extend(normalized.astype(np.float32).tolist())

        return all_vectors

    def _try_ollama_embed(self, texts: Sequence[str]) -> list[list[float]] | None:
        if not self.ollama_embed_model:
            return None
        try:
            resp = httpx.post(
                f"{self.ollama_host}/api/embed",
                json={"model": self.ollama_embed_model, "input": list(texts)},
                timeout=30.0,
            )
            resp.raise_for_status()
            vectors = resp.json().get("embeddings", [])
            if not vectors or len(vectors) != len(texts):
                return None
            arr = np.array(vectors, dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            arr = arr / np.clip(norms, a_min=1e-12, a_max=None)
            return arr.tolist()
        except Exception:
            return None

    def _embed_offline_lexical(self, texts: Sequence[str], dim: int = 384) -> list[list[float]]:
        """Deterministic signed feature hashing (BLAKE2b) with sublinear TF and char n-grams."""
        vectors: list[list[float]] = []
        for text in texts:
            vec = np.zeros(dim, dtype=np.float32)
            tokens = TOKEN_RE.findall(str(text).lower())
            features: dict[str, float] = {}
            for tok in tokens:
                features[f"w:{tok}"] = features.get(f"w:{tok}", 0.0) + 1.0
                if len(tok) >= 4:
                    for i in range(len(tok) - 2):
                        tri = f"c:{tok[i:i+3]}"
                        features[tri] = features.get(tri, 0.0) + 0.35

            for feat, raw_tf in features.items():
                weight = 1.0 + np.log(raw_tf) if raw_tf > 1.0 else raw_tf
                h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(h[:4], "little") % dim
                sign = 1.0 if (h[4] & 1) == 0 else -1.0
                vec[idx] += sign * float(weight)

            norm = float(np.linalg.norm(vec))
            if norm > 1e-12:
                vec /= norm
            vectors.append(vec.tolist())
        return vectors

    @property
    def info(self) -> EmbeddingInfo:
        if self._info is not None:
            return self._info

        if self.mode == "offline_lexical":
            self._info = EmbeddingInfo(
                backend="offline_lexical",
                model_name="Deterministic Lexical Hash (384d)",
                dimension=384,
                collection_tag="lexical384",
                is_neural=False,
                note="Offline deterministic lexical fallback (ONNX model not enabled).",
            )
            return self._info

        if self.mode == "ollama" and self.ollama_embed_model:
            probe = self._try_ollama_embed(["probe"])
            if probe:
                dim = len(probe[0])
                safe_name = re.sub(r"[^a-z0-9]+", "_", self.ollama_embed_model.lower()).strip("_")
                self._info = EmbeddingInfo(
                    backend="ollama",
                    model_name=self.ollama_embed_model,
                    dimension=dim,
                    collection_tag=f"ollama_{safe_name}_{dim}",
                    is_neural=True,
                    note="Local Ollama embedding model.",
                )
                return self._info

        if self._init_onnx():
            assert self._info is not None
            return self._info

        self._info = EmbeddingInfo(
            backend="offline_lexical",
            model_name="Deterministic Lexical Hash (384d)",
            dimension=384,
            collection_tag="lexical384",
            is_neural=False,
            note="Fallback active because ONNX model was unavailable.",
        )
        return self._info

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        current = self.info
        if current.backend == "ollama":
            out = self._try_ollama_embed(texts)
            if out is not None:
                return out
            if self._init_onnx():
                return self._embed_onnx(texts)
        if current.backend == "onnx_minilm" and self._ort_session is not None:
            return self._embed_onnx(texts)
        return self._embed_offline_lexical(texts)

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]
