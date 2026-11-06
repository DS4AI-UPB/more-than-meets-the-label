"""Agreement between measuring models, overall and by group."""

from __future__ import annotations

import itertools
import re

import pandas as pd

from rona_outlets.analyses.base import Context
from rona_outlets.outlets import GROUPS
from rona_outlets.text.normalize import strip_diacritics

NAME = "agreement"


def normalize_target(s: str) -> str:
    s = strip_diacritics(str(s)).lower()
    return " ".join(re.sub(r"[^\w]+", " ", s).split())


def _sets(m: pd.DataFrame) -> dict:
    m = m.assign(t=m["target"].map(normalize_target))
    m = m[m["t"] != ""]
    labelled = m.groupby("passage_id").apply(
        lambda g: set(zip(g["t"], g["category"], g["polarity"])), include_groups=False
    )
    labels = m.drop_duplicates(["passage_id", "t"]).set_index(["passage_id", "t"])[["category", "polarity"]]
    return {"labelled": labelled.to_dict(), "labels": labels}


def pair_agreement(a: pd.DataFrame, b: pd.DataFrame, passages: set) -> dict:
    """Micro-averaged agreement of b with a over the given passages."""
    sa, sb = _sets(a[a["passage_id"].isin(passages)]), _sets(b[b["passage_id"].isin(passages)])
    na = nb = match = na_l = nb_l = match_l = same = 0
    for pid in passages:
        la, lb = sa["labelled"].get(pid, set()), sb["labelled"].get(pid, set())
        ta, tb = {t for t, _, _ in la}, {t for t, _, _ in lb}
        na, nb, match = na + len(ta), nb + len(tb), match + len(ta & tb)
        na_l, nb_l, match_l = na_l + len(la), nb_l + len(lb), match_l + len(la & lb)
        for t in ta & tb:
            same += tuple(sa["labels"].loc[(pid, t)]) == tuple(sb["labels"].loc[(pid, t)])
    f1 = 2 * match / (na + nb) if na + nb else float("nan")
    f1_l = 2 * match_l / (na_l + nb_l) if na_l + nb_l else float("nan")
    return {
        "passages": len(passages),
        "targets_a": na,
        "targets_b": nb,
        "unlabeled_f1": f1,
        "labeled_f1": f1_l,
        "label_accuracy": same / match if match else float("nan"),
    }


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
