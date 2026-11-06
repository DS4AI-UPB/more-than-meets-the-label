"""``rona-outlets themes [system ...]``: fit the theme models and assign every article (or target)."""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

from rona_outlets.config import Settings
from rona_outlets.data import schema as S
from rona_outlets.data.loaders import InputData
from rona_outlets.embeddings.build import frequent_targets
from rona_outlets.embeddings.store import EmbeddingStore
from rona_outlets.outlets import OutletRegistry
from rona_outlets.themes import quality as Q
from rona_outlets.themes import targets as T
from rona_outlets.themes import topics as TM
from rona_outlets.utils.hashing import file_digest
from rona_outlets.utils.io import atomic_write_json
from rona_outlets.utils.provenance import stamp
from rona_outlets.utils.sampling import cap_per_outlet

log = logging.getLogger("rona_outlets")
TOPIC_SYSTEMS = ("bertopic", "lda", "nmf")
CHUNK = 20_000


def mentions_digest(mentions: pd.DataFrame) -> str:
    cols = mentions[["passage_id", "target"]].astype(str)
    return format(int(pd.util.hash_pandas_object(cols, index=False).sum()) & (2**64 - 1), "016x")


def folder(settings: Settings, system: str) -> Path:
    return Path(settings.path("data")) / "themes" / system


def _text(title: str, text: str) -> str:
    return f"{title}\n{text}"


def balanced_sample(ids: pd.DataFrame, size: int, seed: int) -> pd.DataFrame:
    cap = math.ceil(size / max(ids["outlet"].nunique(), 1))
    return cap_per_outlet(ids, cap, seed).sort_values("article_id", kind="stable").reset_index(drop=True)


def _texts_of(articles_csv: Path, wanted: set[str]) -> dict[str, str]:
    out = {}
    for chunk in pd.read_csv(
        articles_csv, dtype=str, keep_default_na=False, usecols=["article_id", "title", "text"], chunksize=CHUNK
    ):
        sel = chunk[chunk["article_id"].isin(wanted)]
        out.update(zip(sel["article_id"], (_text(t, x) for t, x in zip(sel["title"], sel["text"]))))
    return out


def fit_topics(settings: Settings, system: str) -> dict:
    t, seed = settings.themes, settings.seed
    articles_csv = S.articles_path(settings)
    ids = pd.read_csv(articles_csv, dtype=str, keep_default_na=False, usecols=["article_id", "outlet"])
    vectors = store = None
    if system == "bertopic":
        store = EmbeddingStore.of(settings)
        emb_ids, vectors = store.load("articles")
        if not emb_ids["article_id"].equals(ids["article_id"]):
            raise ValueError(f"{store.root} does not match articles.csv: run `rona-outlets embed articles` again")

    def one_fit(sample_seed: int):
        sample = balanced_sample(ids, t.fit_sample, sample_seed)
        texts = _texts_of(articles_csv, set(sample["article_id"]))
        sample_texts = [texts[a] for a in sample["article_id"]]
        pos = None if vectors is None else ids.reset_index().set_index("article_id").loc[sample["article_id"], "index"]
        sample_vectors = None if vectors is None else vectors[pos.to_numpy()]
        return sample, sample_texts, sample_vectors, TM.fit(system, sample_texts, sample_vectors, settings, sample_seed)

    sample, sample_texts, sample_vectors, model = one_fit(seed)
    log.info("%s: fitted on %d articles (%d topics)", system, len(sample), len(model.topics))

    labels, weights, dists = [], [], []
    if system == "bertopic":
        for start in range(0, len(ids), CHUNK):
            lab, w, _ = model.assign(vectors=vectors[start : start + CHUNK])
            labels.append(lab)
            weights.append(w)
    else:
        for chunk in pd.read_csv(
            articles_csv, dtype=str, keep_default_na=False, usecols=["article_id", "title", "text"], chunksize=CHUNK
        ):
            lab, w, d = model.assign(texts=[_text(a, b) for a, b in zip(chunk["title"], chunk["text"])])
            labels.append(lab)
            weights.append(w)
            dists.append(d.astype(np.float16))
    labels, weights = np.concatenate(labels), np.concatenate(weights)

    sample_labels, _, _ = model.assign(texts=sample_texts, vectors=sample_vectors)
    coh = TM.coherence(model, sample_texts)
    rng = np.random.default_rng(seed)
    evaluation = rng.choice(len(sample), min(5000, len(sample)), replace=False)
    runs = [sample_labels[evaluation]]
    for r in range(1, t.stability_runs):
        _, _, _, other = one_fit(seed + 1000 * r)
        ev_texts = [sample_texts[i] for i in evaluation]
        ev_vectors = None if sample_vectors is None else sample_vectors[evaluation]
        runs.append(other.assign(texts=ev_texts, vectors=ev_vectors)[0])
    table = TM.describe(model, labels, coh)
    quality = {
        "system": system,
        "topics": len(model.topics),
        "outliers": float((labels == -1).mean()),
        "npmi_mean": float(np.nanmean(coh)) if len(coh) else float("nan"),
        "diversity": Q.diversity(model.words),
        "stability_ari": Q.stability(runs),
        "stability_runs": len(runs),
        "fit_sample": len(sample),
        "topics_at_least_min_share": int((table["share"] >= t.min_share).sum()),
        **{k: v for k, v in model.info.items() if not isinstance(v, (np.ndarray, list))},
    }
    out = folder(settings, system)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"article_id": ids["article_id"], "topic": labels, "weight": np.round(weights, 4)}).to_csv(
        out / "assignments.csv", index=False
    )
    if dists:
        np.save(out / "distribution.npy", np.concatenate(dists))
    table.to_csv(out / "topics.csv", index=False)
    _write_quality(out, quality, settings, articles_csv, store)
    log.info("%s: %s", system, {k: quality[k] for k in ("topics", "npmi_mean", "diversity", "stability_ari")})
    return quality


def fit_targets(settings: Settings) -> dict:
    t, seed = settings.themes.targets, settings.seed
    registry = OutletRegistry.of(settings)
    data = InputData(settings.path("data"), registry)
    primary = settings.models.primary
    source = data.path(S.MENTIONS, primary)
    mentions = data.mentions(primary)[["passage_id", "target", "category"]].copy()
    del data
    store = EmbeddingStore.of(settings)
    keys, names = store.load("targets")
    keys["mentions"] = pd.to_numeric(keys["mentions"])
    expected = frequent_targets(mentions, t.min_mentions)
    if set(expected["key"]) != set(keys["key"]):
        raise ValueError(
            f"{store.root}/targets.csv does not match mentions_{primary}.csv: run `rona-outlets embed targets`"
        )
    order = keys.sort_values("mentions", ascending=False, kind="stable").index.to_numpy()
    if not (order == np.arange(len(order))).all():
        keys, names = keys.loc[order].reset_index(drop=True), names[order]
    texts_path = Path(settings.path("data")) / S.PASSAGE_TEXTS.filename()
    chunks = (
        pd.read_csv(texts_path, dtype=str, keep_default_na=False, chunksize=50_000) if texts_path.exists() else iter(())
    )
    context = T.context_vectors(keys["key"], mentions, chunks, seed)
    x = T.represent(names, context, t.context_weight)
    labels, info = T.cluster(x, keys["mentions"].to_numpy(), t)
    keys["theme"] = labels
    themes = T.theme_table(keys, mentions, len(mentions))
    quality = {
        "system": "targets",
        **info,
        "coverage": float(keys["mentions"].sum() / max(len(mentions), 1)),
        "stability_ari": T.stability(x, t, seed),
        "themes_at_least_min_share": int((themes["share"] >= settings.themes.min_share).sum()),
        "context": texts_path.exists(),
    }
    out = folder(settings, "targets")
    out.mkdir(parents=True, exist_ok=True)
    keys.to_csv(out / "keys.csv", index=False)
    themes.to_csv(out / "themes.csv", index=False)
    _write_quality(out, quality, settings, source, store, digest=mentions_digest(mentions))
    log.info("targets: %s", quality)
    return quality


def _write_quality(
    out: Path, quality: dict, settings: Settings, source: Path, store: EmbeddingStore | None, digest: str | None = None
) -> None:
    atomic_write_json(
        out / "quality.json",
        {
            **quality,
            **stamp(),
            "input": {"file": source.name, "sha256": digest or file_digest(source)},
            "embeddings": store.meta() if store is not None else None,
            "settings": {
                "seed": settings.seed,
                "themes": {k: str(getattr(settings.themes, k)) for k in settings.themes.__dataclass_fields__},
            },
        },
    )


def fit_all(settings: Settings, systems: list[str] | None = None) -> dict:
    systems = systems or [s for s in settings.themes.systems if s != "categories"]
    out = {}
    for system in systems:
        out[system] = fit_targets(settings) if system == "targets" else fit_topics(settings, system)
    return out
