"""Agreement between measuring models, overall and by group, computed with agreemint (stats/agreement.py)."""

from __future__ import annotations

import itertools

import pandas as pd

from rona_outlets.analyses.base import Context
from rona_outlets.outlets import GROUPS
from rona_outlets.stats import agreement as A

NAME = "agreement"


def _tuples(m: pd.DataFrame, passages: set) -> dict:
    m = m[m["passage_id"].isin(passages) & (m["target"].astype(str).str.strip() != "")]
    out: dict = {p: [] for p in passages}
    for p, t, c, pol in zip(m["passage_id"], m["target"], m["category"], m["polarity"]):
        out[p].append((str(t), str(c), str(pol)))
    return out


def pair_agreement(a: pd.DataFrame, b: pd.DataFrame, passages: set) -> dict:
    """Agreement of two models on the targets of the given passages (agreemint, exact after normalization)."""
    return {"passages": len(passages), **A.target_agreement(_tuples(a, passages), _tuples(b, passages)),
            "agreemint": A.VERSION}


def run(ctx: Context) -> dict:
    sources = [s for s in ctx.data.sources]
    frames = {s: ctx.data.mentions(s) for s in sources}
    frames = {s: f for s, f in frames.items() if (f["target"] != "").any()}
    if len(frames) < 2:
        return {"skipped": "needs two mentions_<source>.csv files with a target column"}
    from rona_outlets.analyses.models import common_articles

    rows = []
    for a, b in itertools.combinations(frames, 2):
        both = common_articles(ctx, [a, b])
        fa, fb = frames[a], frames[b]
        fa, fb = fa[fa["article_id"].isin(both)], fb[fb["article_id"].isin(both)]
        common = set(fa["passage_id"]) | set(fb["passage_id"])
        group_of = pd.concat([fa, fb]).drop_duplicates("passage_id").set_index("passage_id")["group"]
        for g in ("all", *GROUPS):
            ps = common if g == "all" else {p for p in common if group_of.get(p) == g}
            rows.append(
                {"source_a": a, "source_b": b, "passages_of": g, "articles": len(both), **pair_agreement(fa, fb, ps)}
            )
    t = pd.DataFrame(rows)
    ctx.store.write(NAME, "pairs", t)
    return {"pairs": len(t) // 3}
