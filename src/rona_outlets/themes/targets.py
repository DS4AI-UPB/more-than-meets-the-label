"""Target themes: the targets the measuring model extracted, grouped into themes."""

from __future__ import annotations

import logging
from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, silhouette_score

from rona_outlets.config import TargetThemeSettings
from rona_outlets.embeddings.encoders import l2
from rona_outlets.text.normalize import target_key

log = logging.getLogger("rona_outlets")


def context_vectors(
    keys: pd.Series, mentions: pd.DataFrame, passage_texts: Iterable[pd.DataFrame], seed: int, dims: int = 100
) -> np.ndarray:
    """Centroid of the LSA vectors of the passages each key occurs in."""
    index = {k: i for i, k in enumerate(keys)}
    m = mentions[["passage_id", "target"]].assign(key=mentions["target"].map(target_key))
    m = m[m["key"].isin(index)].drop_duplicates(["passage_id", "key"])
    by_passage = m.groupby("passage_id")["key"].apply(lambda s: [index[k] for k in s]).to_dict()
    sums, counts = None, np.zeros(len(keys))
    vec = svd = None
    for chunk in passage_texts:
        chunk = chunk[chunk["passage_id"].isin(by_passage)]
        if not len(chunk):
            continue
        if vec is None:
            vec = TfidfVectorizer(min_df=2, max_features=50_000, sublinear_tf=True).fit(chunk["text"])
            k = max(2, min(dims, len(vec.vocabulary_) - 1, len(chunk) - 1))
            svd = TruncatedSVD(k, random_state=seed).fit(vec.transform(chunk["text"]))
            sums = np.zeros((len(keys), k))
        z = svd.transform(vec.transform(chunk["text"]))
        for row, pid in zip(z, chunk["passage_id"]):
            idx = by_passage[pid]
            sums[idx] += row
            counts[idx] += 1
    if sums is None:
        return np.zeros((len(keys), 1), dtype=np.float32)
    return (sums / np.where(counts == 0, 1, counts)[:, None]).astype(np.float32)


def represent(names: np.ndarray, context: np.ndarray, weight: float, chunk: int = 65_536) -> np.ndarray:
    use_context = weight > 0 and context.shape[1] > 1
    parts = [(names, names.mean(axis=0, keepdims=True), np.sqrt(1 - weight))]
    if use_context:
        parts.append((context, context.mean(axis=0, keepdims=True), np.sqrt(weight)))
    out = np.empty((len(names), sum(p[0].shape[1] for p in parts)), dtype=np.float32)
    for i in range(0, len(names), chunk):
        blocks = [w * l2(x[i : i + chunk] - mean) for x, mean, w in parts]
        out[i : i + chunk] = l2(np.hstack(blocks))
    return out


def cluster(x: np.ndarray, mentions: np.ndarray, cfg: TargetThemeSettings) -> tuple[np.ndarray, dict]:
    core = min(len(x), cfg.max_cluster)
    k = max(2, min(cfg.themes, core - 1))
    ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(x[:core])
    centroids = l2(np.vstack([x[:core][ward == t].mean(axis=0) for t in range(k)]))
    labels = np.empty(len(x), dtype=int)
    labels[:core] = ward
    if len(x) > core:
        labels[core:] = (x[core:] @ centroids.T).argmax(axis=1)
    info = {"themes": k, "clustered_keys": core, "assigned_keys": len(x) - core}
    if core > k + 1:
        sample = np.arange(core) if core <= 5000 else np.random.default_rng(0).choice(core, 5000, replace=False)
        info["silhouette"] = float(silhouette_score(x[sample], ward[sample], metric="cosine"))
    return labels, info


def stability(x: np.ndarray, cfg: TargetThemeSettings, seed: int) -> float:
    core = min(len(x), cfg.max_cluster)
    if core < 20:
        return float("nan")
    rng = np.random.default_rng(seed)
    a, b = (np.sort(rng.choice(core, int(0.8 * core), replace=False)) for _ in range(2))
    k = max(2, min(cfg.themes, len(a) - 1))
    la = dict(zip(a, AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(x[a])))
    lb = dict(zip(b, AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(x[b])))
    common = sorted(set(la) & set(lb))
    return float(adjusted_rand_score([la[i] for i in common], [lb[i] for i in common]))


def theme_table(keys: pd.DataFrame, mentions: pd.DataFrame, total_mentions: int) -> pd.DataFrame:
    """One row per theme: label (most mentioned members), members, mentions, share of all mentions, main category."""
    m = mentions.assign(key=mentions["target"].map(target_key)).merge(keys[["key", "theme"]], on="key")
    cat = m.groupby(["theme", "category"]).size().rename("n").reset_index()
    main = cat.sort_values(["theme", "n"], ascending=[True, False]).drop_duplicates("theme").set_index("theme")
    rows = []
    for t, g in keys.groupby("theme"):
        g = g.sort_values("mentions", ascending=False)
        n = int(g["mentions"].sum())
        rows.append(
            {
                "theme": int(t),
                "label": ", ".join(g["surface"].head(4)),
                "members": len(g),
                "mentions": n,
                "share": n / total_mentions if total_mentions else float("nan"),
                "main_category": main["category"].get(t, ""),
                "category_share": main["n"].get(t, 0) / n if n else float("nan"),
                "top_members": "; ".join(g["surface"].head(12)),
            }
        )
    return pd.DataFrame(rows).sort_values("mentions", ascending=False).reset_index(drop=True)
