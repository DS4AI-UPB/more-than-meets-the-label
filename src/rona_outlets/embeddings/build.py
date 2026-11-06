"""``rona-outlets embed [articles|targets]``: encode the corpus."""

from __future__ import annotations

import logging
import shutil

import numpy as np
import pandas as pd

from rona_outlets.config import Settings
from rona_outlets.data import schema as S
from rona_outlets.embeddings.encoders import LsaEncoder, make_encoder
from rona_outlets.embeddings.store import EmbeddingStore
from rona_outlets.text.normalize import target_key
from rona_outlets.utils.hashing import file_digest
from rona_outlets.utils.io import atomic_write_json
from rona_outlets.utils.provenance import stamp

log = logging.getLogger("rona_outlets")
TARGET_BLOCK = 100_000


def article_text(title: str, text: str, words: int) -> str:
    return f"{title}\n{' '.join(str(text).split()[:words])}".strip()


def _check_corpus(store: EmbeddingStore, sha: str) -> None:
    old = store.meta()
    if old.get("corpus_sha256") and old["corpus_sha256"] != sha:
        raise RuntimeError(f"{store.root} was computed on another articles.csv: remove the folder or use another name")


def embed_articles(settings: Settings) -> EmbeddingStore:
    e = settings.embeddings
    store = EmbeddingStore.of(settings)
    articles_csv = S.articles_path(settings)
    sha = file_digest(articles_csv)
    _check_corpus(store, sha)
    chunks = store.root / "chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    encoder = None
    if e.model == "lsa":
        sample = pd.read_csv(articles_csv, dtype=str, keep_default_na=False, usecols=["title", "text"])
        sample = sample.sample(min(len(sample), 50_000), random_state=settings.seed)
        encoder = LsaEncoder(e.dimensions, "word", settings.seed).fit(
            [article_text(t, x, e.article_words) for t, x in zip(sample["title"], sample["text"])]
        )
    reader = pd.read_csv(
        articles_csv, dtype=str, keep_default_na=False, usecols=["article_id", "title", "text"], chunksize=e.chunk
    )
    n = 0
    for i, chunk in enumerate(reader):
        out = chunks / f"articles-{i:05d}.npy"
        if out.exists() and (chunks / f"articles-{i:05d}.csv").exists():
            n += len(chunk)
            continue
        if encoder is None:
            encoder = make_encoder(
                e.model, e.batch_size, e.max_length, e.dimensions, settings.seed, precision=e.precision
            )
        x = encoder.encode([article_text(t, x, e.article_words) for t, x in zip(chunk["title"], chunk["text"])])
        np.save(out, x.astype(np.float16))
        chunk[["article_id"]].to_csv(chunks / f"articles-{i:05d}.csv", index=False)
        n += len(chunk)
        log.info("embedded %d articles", n)
    parts = sorted(chunks.glob("articles-*.npy"))
    x = np.concatenate([np.load(p) for p in parts])
    ids = pd.concat([pd.read_csv(p.with_suffix(".csv"), dtype=str) for p in parts], ignore_index=True)
    store.save("articles", ids, x)
    shutil.rmtree(chunks)
    _write_meta(store, settings, sha, articles=len(ids), dimensions=int(x.shape[1]))
    log.info("%d article vectors (%d dimensions) -> %s", len(ids), x.shape[1], store.root)
    return store


def frequent_targets(mentions: pd.DataFrame, min_mentions: int) -> pd.DataFrame:
    m = mentions[~mentions["target"].isin(["", "NULL"])]
    m = m.assign(key=m["target"].map(target_key))
    m = m[m["key"] != ""]
    counts = m.groupby("key").size().rename("mentions")
    surface = m.groupby(["key", "target"]).size().rename("n").reset_index()
    surface = surface.sort_values(["key", "n", "target"], ascending=[True, False, True]).drop_duplicates("key")
    t = surface.set_index("key")[["target"]].join(counts).reset_index().rename(columns={"target": "surface"})
    return t[t["mentions"] >= min_mentions].sort_values("mentions", ascending=False).reset_index(drop=True)


def embed_targets(settings: Settings, mentions: pd.DataFrame) -> EmbeddingStore:
    e = settings.embeddings
    store = EmbeddingStore.of(settings)
    t = frequent_targets(mentions, settings.themes.targets.min_mentions)
    if not len(t):
        raise ValueError("no target with enough mentions to embed")
    if e.model == "lsa":
        x = (
            LsaEncoder(min(e.dimensions, 128), "char", settings.seed)
            .fit(t["surface"].tolist())
            .encode(t["surface"].tolist())
        )
    else:
        encoder = make_encoder(e.model, e.batch_size, 64, e.dimensions, settings.seed, precision=e.precision)
        surfaces = t["surface"].tolist()
        x = np.empty((len(surfaces), 0), dtype=np.float16)
        for i in range(0, len(surfaces), TARGET_BLOCK):
            block = encoder.encode(surfaces[i : i + TARGET_BLOCK])
            if not x.shape[1]:
                x = np.empty((len(surfaces), block.shape[1]), dtype=np.float16)
            x[i : i + len(block)] = block
            log.info("embedded %d of %d targets", min(i + TARGET_BLOCK, len(surfaces)), len(surfaces))
    store.save("targets", t, x)
    _write_meta(store, settings, store.meta().get("corpus_sha256", ""), targets=len(t))
    log.info("%d target vectors -> %s", len(t), store.root)
    return store


def _write_meta(store: EmbeddingStore, settings: Settings, sha: str, **counts) -> None:
    meta = store.meta()
    meta.update(
        {
            "encoder": settings.embeddings.model,
            "settings": {k: getattr(settings.embeddings, k) for k in settings.embeddings.__dataclass_fields__},
            "corpus_sha256": sha or meta.get("corpus_sha256", ""),
            **stamp("updated"),
            **counts,
        }
    )
    atomic_write_json(store.root / "meta.json", meta)
