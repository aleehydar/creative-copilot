"""Embedding providers. Gemini in production; a deterministic hash embedder for offline tests."""
from __future__ import annotations

import logging
import re
import time
import zlib
from typing import Protocol

import numpy as np

from ..config import get_settings

log = logging.getLogger("copilot.embeddings")


class EmbeddingError(Exception):
    pass


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def _normalise(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    return (m / np.where(n == 0, 1, n)).astype(np.float32)


class GeminiEmbedder:
    def __init__(self, api_key: str, model: str, dim: int, batch_size: int = 32):
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self.model, self.dim, self.batch_size = model, dim, batch_size

    def _embed(self, texts: list[str], task_type: str) -> np.ndarray:
        from google.genai import types

        rows: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            for attempt in range(6):
                try:
                    resp = self._client.models.embed_content(
                        model=self.model, contents=batch,
                        config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.dim))
                    rows += [e.values for e in resp.embeddings]
                    break
                except Exception as e:  # noqa: BLE001
                    transient = any(t in str(e) for t in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE"))
                    if transient and attempt < 5:
                        wait = 2 ** attempt
                        log.warning("embedding rate-limited, retrying in %ss", wait)
                        time.sleep(wait)
                        continue
                    raise EmbeddingError(f"{type(e).__name__}: {str(e)[:200]}") from e
        # Truncated Gemini embeddings (dim < 3072) are not unit length: normalise ourselves.
        return _normalise(np.array(rows, dtype=np.float32))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


class HashEmbedder:
    """Bag-of-hashed-words vectors. Deterministic and offline: lets tests exercise the whole
    retrieval path without a network. Not used in production."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            h = zlib.crc32(tok.encode())
            v[h % self.dim] += 1.0
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalise(np.stack([self._vec(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalise(self._vec(text)[None, :])[0]


def get_embedder() -> Embedder | None:
    """None => retrieval degrades to keyword-only instead of failing."""
    s = get_settings()
    if not s.gemini_api_key:
        return None
    return GeminiEmbedder(s.gemini_api_key, s.embedding_model, s.embedding_dim)
