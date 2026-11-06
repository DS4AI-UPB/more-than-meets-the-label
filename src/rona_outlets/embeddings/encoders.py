"""Text encoders: every encoder returns L2-normalized float32 vectors, one row per text."""

from __future__ import annotations

import logging
from typing import Protocol

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

log = logging.getLogger("rona_outlets")


class Encoder(Protocol):
    name: str

    def encode(self, texts: list[str]) -> np.ndarray: ...


def l2(x: np.ndarray, chunk: int = 65_536) -> np.ndarray:
    out = np.empty(x.shape, dtype=np.float32)
    for i in range(0, len(x), chunk):
        b = np.asarray(x[i : i + chunk])
        if b.dtype != np.float64:
            b = b.astype(np.float32)
        norm = np.linalg.norm(b, axis=1, keepdims=True)
        np.divide(b, np.where(norm == 0, 1, norm), out=out[i : i + chunk])
    return out


class SentenceTransformerEncoder:
    """`precision` "auto" runs the model in float16 on a GPU and in float32 on the CPU."""

    def __init__(
        self,
        model: str,
        batch_size: int = 64,
        max_length: int = 512,
        device: str | None = None,
        precision: str = "auto",
    ):
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed: pip install -r requirements-gpu.txt, "
                'or set [embeddings] model = "lsa" for the CPU encoder'
            ) from exc
        self.name = model
        self.model = SentenceTransformer(model, device=device)
        on_gpu = self.model.device.type == "cuda"
        dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}.get(
            "float16" if precision == "auto" and on_gpu else precision
        )
        if dtype is not None:
            self.model.to(dtype)
        self.model.max_seq_length = max_length
        self.batch_size = batch_size
        log.info(
            "encoder %s on %s (%s), max %d tokens, batch %d",
            model,
            self.model.device,
            str(dtype or torch.float32).removeprefix("torch."),
            max_length,
            batch_size,
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        x = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_tensor=True,
            show_progress_bar=False,
        )
        return l2(x.cpu().numpy())


class LsaEncoder:
    """Fitted on the texts it first encodes (or on `fit`), then frozen."""

    def __init__(self, dimensions: int = 256, analyzer: str = "word", seed: int = 13, max_features: int = 100_000):
        self.name = f"lsa-{analyzer}-{dimensions}"
        self.dimensions, self.seed = dimensions, seed
        if analyzer == "char":
            self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True)
        else:
            self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=max_features, sublinear_tf=True)
        self.svd: TruncatedSVD | None = None

    def fit(self, texts: list[str]) -> LsaEncoder:
        X = self.vec.fit_transform(texts)
        k = max(2, min(self.dimensions, X.shape[1] - 1, X.shape[0] - 1))
        self.svd = TruncatedSVD(k, random_state=self.seed).fit(X)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.svd is None:
            self.fit(texts)
        return l2(self.svd.transform(self.vec.transform(texts)))


def make_encoder(
    model: str,
    batch_size: int = 64,
    max_length: int = 512,
    dimensions: int = 256,
    seed: int = 13,
    analyzer: str = "word",
    precision: str = "auto",
) -> Encoder:
    if model == "lsa":
        return LsaEncoder(dimensions, analyzer, seed)
    return SentenceTransformerEncoder(model, batch_size, max_length, precision=precision)
