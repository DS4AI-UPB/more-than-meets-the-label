"""Whether outlets separate by group without labels, over several representations."""

from __future__ import annotations

import logging
from collections import Counter

import numpy as np
import pandas as pd
from outletwise import multivariate as MV
from sklearn.metrics import adjusted_mutual_info_score, normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors

from rona_outlets.analyses import style as ST
from rona_outlets.analyses import units as U
from rona_outlets.analyses.base import Context
from rona_outlets.analyses.vocabulary import outlet_word_counts
from rona_outlets.data import schema as S
from rona_outlets.embeddings.store import EmbeddingStore
from rona_outlets.outlets import UNRELIABLE
from rona_outlets.stats.lexical import js_distance_matrix, nearest_neighbours, neighbour_assortativity
from rona_outlets.text.normalize import target_key
from rona_outlets.themes.fit import folder
from rona_outlets.utils.sampling import cap_per_outlet

log = logging.getLogger("rona_outlets")
NAME = "unsupervised"


def _cosine_distance(x: np.ndarray) -> np.ndarray:
    x = x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)
    return np.clip(1 - x @ x.T, 0, 2)


def _euclidean(x: np.ndarray) -> np.ndarray:
    return np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(-1))


def _zscore(x: np.ndarray) -> np.ndarray:
    sd = x.std(axis=0, ddof=1)
    return (x - x.mean(axis=0)) / np.where(sd == 0, 1, sd)


def vocabulary_profiles(sample: pd.DataFrame, outlets: list[str], vocab: int = 5000, function_words: int = 150):
    counts, _ = outlet_word_counts(sample[sample["outlet"].isin(outlets)])
    total = Counter()
    for c in counts.values():
        total.update(c)
    words = [w for w, _ in total.most_common(vocab)]
    M = np.array([[counts[o].get(w, 0) for w in words] for o in outlets], dtype=float)
    js = js_distance_matrix(M)
    rel = M[:, :function_words] / M.sum(axis=1, keepdims=True).clip(1)
    z = _zscore(rel)
    delta = np.abs(z[:, None, :] - z[None, :, :]).mean(-1)
    return js, delta


def distribution_distance(frame: pd.DataFrame, outlets: list[str], column: str = "unit") -> np.ndarray:
    t = pd.crosstab(frame["outlet"], frame[column]).reindex(outlets, fill_value=0)
    return js_distance_matrix(t.to_numpy(float) + 1e-6)


def representations(ctx: Context) -> tuple[dict[str, np.ndarray], list[str], dict]:
    """name -> distance matrix over the same outlets (those with enough articles), and notes."""
    u = ctx.settings.unsupervised
    spec = ctx.settings.spec(ctx.settings.robustness.specification)
    reps, notes = {}, {}
    groups = ctx.registry.groups()
    primary = ctx.settings.models.primary
    if ctx.data.has(S.ARTICLES):
        art = ctx.data.articles()
        sample = cap_per_outlet(art, u.per_outlet, ctx.seed)
        sizes = sample["outlet"].value_counts()
        outlets = sorted(o for o in sizes.index if sizes[o] >= spec.min_outlet_articles and o in groups)
    else:
        art = sample = None
        m = ctx.data.mentions(primary)
        sizes = m.groupby("outlet")["article_id"].nunique()
        outlets = sorted(o for o in sizes.index if sizes[o] >= spec.min_outlet_articles)
    notes["outlets"] = len(outlets)
    if sample is not None:
        reps["vocabulary"], reps["function words"] = vocabulary_profiles(sample, outlets, 5000, u.function_words)
        feats = ST.outlet_means(ST.compute_features(sample[sample["outlet"].isin(outlets)])).set_index("outlet")
        reps["style"] = _euclidean(_zscore(feats.loc[outlets, list(ST.FEATURES)].to_numpy(float)))
        store = EmbeddingStore.of(ctx.settings)
        if store.has("articles"):
            ids, x = store.load("articles")
            outlet_of = art.set_index("article_id")["outlet"].reindex(ids["article_id"]).to_numpy()
            cent = np.vstack([x[outlet_of == o].mean(axis=0) for o in outlets])
            del x
            reps["embeddings"] = _cosine_distance(cent)
        else:
            notes["embeddings"] = f"no {store.root}: run `rona-outlets embed articles`"
        for system in ("bertopic", "lda", "nmf"):
            f = folder(ctx.settings, system) / "assignments.csv"
            if f.exists():
                a = pd.read_csv(f, dtype={"article_id": str}).merge(art[["article_id", "outlet"]], on="article_id")
                reps[f"topics ({system})"] = distribution_distance(a.rename(columns={"topic": "unit"}), outlets)
    if ctx.data.has(S.MENTIONS, primary):
        m = ctx.data.mentions(primary)
        reps["categories"] = distribution_distance(m.rename(columns={"category": "unit"}), outlets)
        keys = folder(ctx.settings, "targets") / "keys.csv"
        if keys.exists():
            k = pd.read_csv(keys, dtype={"key": str}, keep_default_na=False)
            theme = m["target"].map(target_key).map(dict(zip(k["key"], k["theme"])))
            reps["target themes"] = distribution_distance(m.assign(unit=theme).dropna(subset=["unit"]), outlets)
        mu = U.with_units(m, ctx.taxonomy, spec)
        neg = (
            mu.assign(neg=(mu["polarity"] == "negative").astype(float))
            .pivot_table(index="outlet", columns="unit", values="neg", aggfunc="mean")
            .reindex(outlets)
        )
        neg = neg[[c for c in ctx.taxonomy.macro_ids if c in neg.columns]]
        reps["tone"] = _euclidean(_zscore(neg.fillna(neg.mean()).to_numpy(float)))
    return reps, outlets, notes


def test_representation(D: np.ndarray, is_b: np.ndarray, ctx: Context) -> tuple[dict, pd.DataFrame]:
    u = ctx.settings.unsupervised
    n, seed = u.permutations, ctx.seed
    row = {**MV.permanova(D, is_b, n, seed), **MV.permdisp(D, is_b, n, seed), **MV.welch_wd(D, is_b, n, seed)}
    row.update(MV.silhouette_test(D, is_b, min(n, 999), seed))
    a = neighbour_assortativity(nearest_neighbours(D, 1)[:, 0], is_b, n, seed)["all"]
    row.update(
        {
            "same_group_neighbour": a["observed"] / a["outlets"],
            "same_group_neighbour_expected": a["expected"] / a["outlets"],
            "p_assortativity": a["p"],
        }
    )
    for method, clusters in MV.clusterings(D, 2, seed).items():
        r = MV.agreement(clusters, is_b, min(n, 999), seed)
        row.update({f"{method}_ari": r["ari"], f"{method}_ami": r["ami"], f"{method}_p": r["p_ari"]})
    ks = MV.best_k(D, ctx.settings.unsupervised.max_k)
    if len(ks) and ks["silhouette"].notna().any():
        best = int(ks.loc[ks["silhouette"].idxmax(), "k"])
        clusters = MV.clusterings(D, best, seed)["average"]
        r = MV.agreement(clusters, is_b, min(n, 999), seed)
        row.update({"best_k": best, "best_k_silhouette": float(ks["silhouette"].max()), "best_k_ari": r["ari"]})
    return row, ks


def article_level(ctx: Context) -> tuple[pd.DataFrame, pd.DataFrame]:
    """NMI of topics with outlet and group; kNN purity on embeddings."""
    u = ctx.settings.unsupervised
    rows = []
    if not ctx.data.has(S.ARTICLES):
        return pd.DataFrame(), pd.DataFrame()
    art = ctx.data.articles()[["article_id", "outlet", "group"]]
    for system in ("bertopic", "lda", "nmf"):
        f = folder(ctx.settings, system) / "assignments.csv"
        if not f.exists():
            continue
        a = pd.read_csv(f, dtype={"article_id": str}).merge(art, on="article_id")
        rows.append(
            {
                "system": system,
                "articles": len(a),
                "nmi_outlet": normalized_mutual_info_score(a["outlet"], a["topic"]),
                "nmi_group": normalized_mutual_info_score(a["group"], a["topic"]),
                "ami_outlet": adjusted_mutual_info_score(a["outlet"], a["topic"]),
                "ami_group": adjusted_mutual_info_score(a["group"], a["topic"]),
            }
        )
    knn = pd.DataFrame()
    store = EmbeddingStore.of(ctx.settings)
    if store.has("articles"):
        ids, x = store.load("articles")
        inside = ids["article_id"].isin(set(art["article_id"])).to_numpy()
        ids, x = ids[inside].reset_index(drop=True), x[inside]
        meta = art.set_index("article_id").loc[ids["article_id"]].reset_index()
        per = max(1, u.knn_sample // max(meta["outlet"].nunique(), 1))
        sample = cap_per_outlet(meta.reset_index(), per, ctx.seed)
        xs = x[sample["index"].to_numpy()]
        k = min(u.neighbours, len(sample) - 1)
        if k >= 1:
            idx = (
                NearestNeighbors(n_neighbors=k + 1, metric="cosine")
                .fit(xs)
                .kneighbors(xs, return_distance=False)[:, 1:]
            )
            outl, grp = sample["outlet"].to_numpy(), sample["group"].to_numpy()
            same_outlet = (outl[idx] == outl[:, None]).mean(1)
            same_group = (grp[idx] == grp[:, None]).mean(1)
            share_o = sample["outlet"].map(sample["outlet"].value_counts(normalize=True)).to_numpy()
            share_g = sample["group"].map(sample["group"].value_counts(normalize=True)).to_numpy()
            knn = (
                pd.DataFrame(
                    {
                        "group": grp,
                        "outlet": outl,
                        "same_outlet": same_outlet,
                        "same_outlet_chance": share_o,
                        "same_group": same_group,
                        "same_group_chance": share_g,
                        "same_group_other_outlet": ((grp[idx] == grp[:, None]) & (outl[idx] != outl[:, None])).mean(1),
                    }
                )
                .groupby(["group", "outlet"])
                .mean()
                .reset_index()
            )
    return pd.DataFrame(rows), knn


def run(ctx: Context) -> dict:
    reps, outlets, notes = representations(ctx)
    if len(outlets) < 6 or not reps:
        return {"skipped": f"needs >= 6 outlets with enough articles and a representation ({notes})"}
    groups = ctx.registry.groups()
    is_b = np.array([groups[o] == UNRELIABLE for o in outlets])
    rows, coords, ks_all = [], [], []
    for name, D in reps.items():
        D = np.nan_to_num((D + D.T) / 2)
        np.fill_diagonal(D, 0)
        row, ks = test_representation(D, is_b, ctx)
        rows.append({"representation": name, "outlets": len(outlets), **row})
        xy = MV.mds(D)
        coords.append(
            pd.DataFrame(
                {
                    "representation": name,
                    "outlet": outlets,
                    "group": [groups[o] for o in outlets],
                    "x": xy[:, 0],
                    "y": xy[:, 1],
                }
            )
        )
        ks_all.append(ks.assign(representation=name))
        reps[name] = D
    tests = pd.DataFrame(rows)
    ctx.store.write(NAME, "tests", tests)
    ctx.store.write(NAME, "maps", pd.concat(coords, ignore_index=True))
    ctx.store.write(NAME, "silhouette_by_k", pd.concat(ks_all, ignore_index=True))
    names = list(reps)
    mantel = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            mantel.append(
                {
                    "a": a,
                    "b": b,
                    **MV.mantel(reps[a], reps[b], min(ctx.settings.unsupervised.permutations, 999), ctx.seed),
                }
            )
    ctx.store.write(NAME, "mantel", pd.DataFrame(mantel))
    nmi, knn = article_level(ctx)
    if len(nmi):
        ctx.store.write(NAME, "topic_mutual_information", nmi)
    if len(knn):
        ctx.store.write(NAME, "knn_purity", knn)
    ctx.store.write_json(NAME, "notes", notes)
    best = tests.sort_values("r2", ascending=False).iloc[0]
    return {
        "representations": len(tests),
        "outlets": len(outlets),
        "largest_r2": f"{best['representation']} ({best['r2']:.2f}, p = {best['p_permanova']:.3f})",
        "separating_at_05": tests.loc[tests["p_permanova"] < 0.05, "representation"].tolist(),
    }


def missing(ctx: Context) -> str | None:
    if ctx.data.has(S.ARTICLES) or ctx.data.has(S.MENTIONS, ctx.settings.models.primary):
        return None
    return "no articles.csv and no mentions"
