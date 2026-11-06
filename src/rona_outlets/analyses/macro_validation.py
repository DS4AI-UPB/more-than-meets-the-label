"""Whether the co-occurrence of categories supports the deductive macro-categories."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from rona_outlets.analyses.base import Context
from rona_outlets.taxonomy import Taxonomy
from rona_outlets.utils.permutation import permutation_p

NAME = "macro_validation"
PERMUTATIONS = 2000


def npmi_matrix(x: np.ndarray) -> np.ndarray:
    x = (np.asarray(x) > 0).astype(float)
    n = max(len(x), 1)
    p = x.mean(axis=0)
    pij = (x.T @ x) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log(pij / np.outer(p, p))
        out = pmi / -np.log(pij)
    out[pij == 0] = -1.0
    out[~np.isfinite(out)] = 0.0
    np.fill_diagonal(out, 1.0)
    return out


def cooccurrence(mentions: pd.DataFrame, cats: list[str]) -> pd.DataFrame:
    x = pd.crosstab(mentions["passage_id"], mentions["category"]).reindex(columns=cats, fill_value=0).to_numpy()
    return pd.DataFrame(npmi_matrix(x), index=cats, columns=cats)


def validate(
    views: dict[str, pd.DataFrame], cats: list[str], tax: Taxonomy, seed: int, n_perm: int = PERMUTATIONS
) -> pd.DataFrame:
    prior = np.array([tax.macro_ids.index(tax.cat2macro[c]) for c in cats])
    k = len(set(prior))
    rng = np.random.default_rng(seed)
    off = ~np.eye(len(cats), dtype=bool)
    rows = []
    for view, sim in views.items():
        d = np.clip(1 - sim.to_numpy(), 0, 2)
        np.fill_diagonal(d, 0)
        found = fcluster(linkage(squareform((d + d.T) / 2, checks=False), method="average"), k, "maxclust")
        ari = adjusted_rand_score(prior, found)
        perm = np.array([adjusted_rand_score(rng.permutation(prior), found) for _ in range(n_perm)])
        S_ = sim.to_numpy()

        def gap(lab, S_=S_):
            same = np.equal.outer(lab, lab)
            return S_[same & off].mean() - S_[~same].mean()

        same0 = np.equal.outer(prior, prior)
        g0 = gap(prior)
        gperm = np.array([gap(rng.permutation(prior)) for _ in range(n_perm)])
        rows.append(
            {
                "view": view,
                "groups": k,
                "ari": float(ari),
                "ami": float(adjusted_mutual_info_score(prior, found)),
                "p_permutation": permutation_p(perm, ari, greater=True, tol=0.0),
                "mean_within": float(S_[same0 & off].mean()),
                "mean_between": float(S_[~same0].mean()),
                "p_within_gt_between": permutation_p(gperm, g0, greater=True, tol=0.0),
                "data_groups": "; ".join(
                    " + ".join(c for c, f in zip(cats, found) if f == grp) for grp in sorted(set(found))
                ),
            }
        )
    return pd.DataFrame(rows)


def run(ctx: Context) -> dict:
    primary = ctx.settings.models.primary
    m = ctx.data.mentions(primary)
    tax = ctx.taxonomy
    cats = [c for c in tax.category_ids if c in set(m["category"])]
    if len(cats) < 3:
        return {"skipped": "fewer than three categories in the mentions"}
    views = {"co-occurrence (NPMI)": cooccurrence(m, cats)}
    ctx.store.write(NAME, "similarity_npmi", views["co-occurrence (NPMI)"].reset_index(names="category"))
    t = validate(views, cats, tax, ctx.seed)
    ctx.store.write(NAME, "validation", t)
    return {v: round(a, 3) for v, a in zip(t["view"], t["ari"])}
