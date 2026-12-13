"""Sentence embedders for memory retrieval.

Default: ``intfloat/multilingual-e5-small`` (MIT, 118 M parameters, 384 dimensions, about 470 MB fp32;
trained on about 100 languages including Japanese and Chinese). It runs in-process on the CPU: a short query
takes about 8-20 ms with 1-4 threads, which fits the 100 ms retrieval budget without a GPU (GPU 7 measured
slower per query on this shared host, internal architecture). e5 expects ``query: `` / ``passage: ``
prefixes and mean pooling.

``HashEmbedder`` (``model: hash``) is a deterministic character-bigram hashing vectoriser with no model
weights: used by tests and as a no-download fallback. It is not semantic.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from typing import Protocol, Sequence

import numpy as np

from alicization.harness.memory import text as T

DEFAULT_MODEL = "intfloat/multilingual-e5-small"


class Embedder(Protocol):
    model_id: str
    dim: int

    def embed(self, texts: Sequence[str], *, query: bool = False) -> np.ndarray: ...


class HashEmbedder:
    def __init__(self, dim: int = 256):
        self.dim = dim
        self.model_id = f"hash-{dim}"

    def embed(self, texts: Sequence[str], *, query: bool = False) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for term in T.terms(t):
                h = int.from_bytes(hashlib.blake2b(term.encode(), digest_size=8).digest(), "little")
                out[i, h % self.dim] += 1.0 if (h >> 63) else -1.0
            n = np.linalg.norm(out[i])
            if n > 0:
                out[i] /= n
        return out


class E5Embedder:
    """multilingual-e5 family through transformers (loaded lazily on first use; thread-safe for inference)."""

    def __init__(self, model: str = DEFAULT_MODEL, device: str = "cpu", threads: int = 2, max_length: int = 128):
        self.model_name = model
        self.model_id = model.rstrip("/").split("/")[-1] if model.startswith("/") else model
        self.device = device
        self.threads = threads
        self.max_length = max_length
        self.dim = 0
        self._lock = threading.Lock()
        self._tok = None
        self._model = None

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            import torch
            from transformers import AutoModel, AutoTokenizer
            if self.device == "cpu" and self.threads:
                from alicization.torch_threads import configure_cpu_threads
                configure_cpu_threads(self.threads)
            self._tok = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(self.model_name).to(self.device).eval()
            self.dim = int(self._model.config.hidden_size)

    def embed(self, texts: Sequence[str], *, query: bool = False) -> np.ndarray:
        import torch
        if self._model is None:
            self.load()
        prefix = "query: " if query else "passage: "
        with torch.inference_mode():
            b = self._tok([prefix + t for t in texts], return_tensors="pt", padding=True, truncation=True,
                          max_length=self.max_length).to(self.device)
            h = self._model(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
            v = torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1)
            return v.float().cpu().numpy()


class CachedEmbedder:
    """LRU cache for query embeddings (the same follow-up question is often asked twice)."""

    def __init__(self, inner: Embedder, size: int = 512):
        self.inner = inner
        self.size = size
        self._cache: OrderedDict[tuple[str, bool], np.ndarray] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def model_id(self) -> str:
        return self.inner.model_id

    @property
    def dim(self) -> int:
        return self.inner.dim

    def cached(self, text: str, query: bool) -> np.ndarray | None:
        with self._lock:
            v = self._cache.get((text, query))
            if v is not None:
                self._cache.move_to_end((text, query))
            return v

    def embed(self, texts: Sequence[str], *, query: bool = False) -> np.ndarray:
        if len(texts) == 1:
            v = self.cached(texts[0], query)
            if v is not None:
                return v[None, :]
        out = self.inner.embed(texts, query=query)
        if len(texts) == 1:
            with self._lock:
                self._cache[(texts[0], query)] = out[0]
                while len(self._cache) > self.size:
                    self._cache.popitem(last=False)
        return out


def make_embedder(cfg: dict) -> Embedder | None:
    """``{model: none}`` -> None (keyword-only); ``hash`` -> HashEmbedder; otherwise an HF id or local path for E5Embedder."""
    model = (cfg or {}).get("model", DEFAULT_MODEL)
    if not model or model == "none" or not (cfg or {}).get("enabled", True):
        return None
    if model == "hash" or model.startswith("hash-"):
        return CachedEmbedder(HashEmbedder(int(model.split("-")[1]) if "-" in model else 256))
    return CachedEmbedder(E5Embedder(model, device=cfg.get("device", "cpu"), threads=int(cfg.get("threads", 2)),
                                     max_length=int(cfg.get("max_length", 128))))
