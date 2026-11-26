"""Passage-selection bias: the model's passages against random control passages."""

from __future__ import annotations

import numpy as np
import pandas as pd
from outletwise.multiple import holm
from outletwise.outlet_level import (
    bootstrap_interval,
    permutation_test,
    studentized_permutation_test,
    studentized_permutation_values,
)

from rona_outlets.analyses import units as U
from rona_outlets.analyses.base import Context
from rona_outlets.data import schema as S
from rona_outlets.outlets import GROUPS, UNRELIABLE
from rona_outlets.utils.permutation import label_permutations, permutation_p

NAME = "selection"
ALL = "ALL"


def control_articles(passages: pd.DataFrame) -> set[str]:
    return set(passages.loc[passages["selection"] == S.RANDOM, "article_id"])


def passage_profile(passages: pd.DataFrame, mentions: pd.DataFrame) -> pd.DataFrame:
    per = mentions.groupby("passage_id").size()
    p = passages.assign(
        mentions=passages["passage_id"].map(per).fillna(0),
        evaluative=pd.to_numeric(passages.get("has_evaluation", 0), errors="coerce").fillna(0),
    )
    return (
        p.groupby(["group", "selection"])
        .agg(
            passages=("passage_id", "size"),
            evaluative_share=("evaluative", "mean"),
            with_mention_share=("mentions", lambda x: float((x > 0).mean())),
            mentions_per_passage=("mentions", "mean"),
        )
        .reset_index()
    )


def did_test(gaps: pd.DataFrame, n_perm: int, seed: int) -> dict:
    g = gaps[(gaps["n_selected"] > 0) & (gaps["n_random"] > 0)].sort_values("outlet", kind="stable")
    is_b = (g["group"] == UNRELIABLE).to_numpy()
    out = {"did": np.nan, "p_did": np.nan, "outlets_did": len(g)}
    if is_b.sum() < 2 or (~is_b).sum() < 2:
        return out
    ks, ns, kr, nr = (g[c].to_numpy(float) for c in ("k_selected", "n_selected", "k_random", "n_random"))

    def stat(mask: np.ndarray) -> np.ndarray:
        mask = np.atleast_2d(mask)
        with np.errstate(invalid="ignore", divide="ignore"):
            gap_b = (mask @ ks) / (mask @ ns) - (mask @ kr) / (mask @ nr)
            gap_a = ((~mask) @ ks) / ((~mask) @ ns) - ((~mask) @ kr) / ((~mask) @ nr)
        return gap_b - gap_a

    obs = float(stat(is_b)[0])
    null = stat(label_permutations(n_perm, len(g), int(is_b.sum()), seed))
    out.update(did=obs, p_did=permutation_p(null, obs))
    return out


def typical_test(gaps: pd.DataFrame, n_perm: int, seed: int) -> dict:
    g = gaps[(gaps["n_selected"] > 0) & (gaps["n_random"] > 0)].sort_values("outlet", kind="stable")
    is_b = (g["group"] == UNRELIABLE).to_numpy()
    out = {"typical": np.nan, "p_typical": np.nan}
    if is_b.sum() < 2 or (~is_b).sum() < 2:
        return out
    t = studentized_permutation_values(g["gap"].to_numpy(float), is_b, n_perm, seed, exact=True)
    out.update(typical=t["diff"], p_typical=t["p"])
    return out


def group_tests(frame: pd.DataFrame, min_n: int, n_perm: int, n_boot: int, seed: int) -> dict:
    f = frame[frame["n"] >= min_n]
    is_b = (f["group"] == UNRELIABLE).to_numpy()
    if is_b.sum() < 2 or (~is_b).sum() < 2:
        return {"diff": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p": np.nan, "outlets": len(f)}
    c = U.counts(f, min_n)
    perm = permutation_test(c, n_perm, seed)
    lo, hi = bootstrap_interval(c, n_boot, seed)
    outlets = perm["outlets_a"] + perm["outlets_b"]
    return {"diff": perm["diff"], "ci_low": lo, "ci_high": hi, "p": perm["p"], "outlets": outlets}


def _majority(m: pd.DataFrame) -> pd.Series:
    c = m.groupby(["article_id", "unit"]).size().rename("n").reset_index()
    c = c.sort_values(["article_id", "n", "unit"], ascending=[True, False, True], kind="stable")
    return c.drop_duplicates("article_id").set_index("article_id")["unit"]


def topic_agreement(m: pd.DataFrame, units, min_articles: int, n_perm: int, seed: int) -> pd.DataFrame:
    """Macro-categories from random versus selected passages of the same articles (module docstring, topics.csv)."""
    sel = _majority(m[m["selection"] == S.SELECTED])
    rnd = _majority(m[m["selection"] == S.RANDOM])
    both = sel.index.intersection(rnd.index)
    if not len(both):
        return pd.DataFrame()
    art = m.drop_duplicates("article_id").set_index("article_id").loc[both, ["outlet", "group"]]
    art = art.assign(selected=sel.loc[both], random=rnd.loc[both])
    rows = [{"unit": ALL, "articles": len(art), "agreement": float((art["selected"] == art["random"]).mean())}]
    n_out = art.groupby("outlet").size()
    keep = n_out[n_out >= min_articles].index
    a = art[art["outlet"].isin(keep)]
    grp = a.groupby("outlet")["group"].first()
    for unit in units:
        row = {
            "unit": unit,
            "articles": int(((a["selected"] == unit) | (a["random"] == unit)).sum()),
            "agreement": float((a.loc[a["selected"] == unit, "random"] == unit).mean())
            if (a["selected"] == unit).any()
            else np.nan,
        }
        shares = {}
        for src in ("selected", "random"):
            k = (a[src] == unit).groupby(a["outlet"]).sum()
            n = a.groupby("outlet").size()
            frame = pd.DataFrame(
                {
                    "outlet": n.index,
                    "k": k.reindex(n.index).to_numpy(),
                    "n": n.to_numpy(),
                    "group": grp.reindex(n.index).to_numpy(),
                }
            )
            c = U.counts(frame, min_articles)
            t = studentized_permutation_test(c, n_perm, seed, "mean")
            row.update({f"diff_{src}": t["diff"], f"p_{src}": t["p"]})
            shares[src] = k.reindex(n.index) / n
        row["outlet_corr"] = float(np.corrcoef(shares["selected"], shares["random"])[0, 1])
        row["outlets_a"], row["outlets_b"] = int((grp != UNRELIABLE).sum()), int((grp == UNRELIABLE).sum())
        rows.append(row)
    t = pd.DataFrame(rows)
    units_only = t["unit"] != ALL
    for src in ("selected", "random"):
        t.loc[units_only, f"p_{src}_holm"] = holm(t.loc[units_only, f"p_{src}"].to_numpy())
    return t


def run(ctx: Context) -> dict:
    primary = ctx.settings.models.primary
    spec = ctx.settings.spec(ctx.settings.selection.specification)
    s = ctx.settings.outlet_tests
    passages = ctx.data.passages(include_controls=True)
    controls = control_articles(passages)
    if not controls:
        return {"skipped": "no random control passages"}
    passages = passages[passages["article_id"].isin(controls)]
    m = ctx.data.mentions(primary, include_controls=True)
    m = m[m["article_id"].isin(controls)]
    m = m.assign(selection=m["passage_id"].map(passages.set_index("passage_id")["selection"]))
    m = U.with_units(m, ctx.taxonomy, spec)
    units = U.reporting_units(ctx.taxonomy, spec)
    m = m[m["unit"].isin(units)]
    ctx.store.write(NAME, "passages", passage_profile(passages, m))

    neg_rows, gap_rows, test_rows = [], [], []
    for unit in (ALL, *units):
        x = m if unit == ALL else m[m["unit"] == unit]
        x = x.assign(neg=(x["polarity"] == "negative").astype(int))
        for (g, sel), d in x.groupby(["group", "selection"]):
            neg_rows.append(
                {"unit": unit, "group": g, "selection": sel, "mentions": len(d), "negative_share": d["neg"].mean()}
            )
        per = x.groupby(["outlet", "group", "selection"])["neg"].agg(["sum", "size"]).unstack("selection")
        per.columns = [
            f"{'k' if a == 'sum' else 'n'}_{'selected' if b == S.SELECTED else 'random'}" for a, b in per.columns
        ]
        per = per.reindex(columns=["k_selected", "n_selected", "k_random", "n_random"]).fillna(0).reset_index()
        per["gap"] = per["k_selected"] / per["n_selected"].replace(0, np.nan) - per["k_random"] / per[
            "n_random"
        ].replace(0, np.nan)
        gap_rows.append(per.assign(unit=unit))
        row = {"unit": unit, "name": "all units" if unit == ALL else ctx.taxonomy.name(unit)}
        # the common set: outlets with at least min_outlet_mentions in both passage types. The difference in
        # differences is computed on it, so the "_common" columns satisfy did == diff_selected_common -
        # diff_random_common; the unsuffixed columns keep every outlet eligible for that passage type alone.
        eligible = per[(per["n_selected"] >= spec.min_outlet_mentions) & (per["n_random"] >= spec.min_outlet_mentions)]
        for sel in ("random", "selected"):
            for frame, suffix in ((per, ""), (eligible, "_common")):
                f = frame.rename(columns={f"k_{sel}": "k", f"n_{sel}": "n"})
                t = group_tests(f, spec.min_outlet_mentions, s.permutations, s.bootstrap, ctx.seed)
                row.update({f"{key}_{sel}{suffix}": v for key, v in t.items()})
        row.update(did_test(eligible, s.permutations, ctx.seed))
        row.update(typical_test(eligible, s.permutations, ctx.seed))
        test_rows.append(row)
    tests = pd.DataFrame(test_rows)
    units_only = tests["unit"] != ALL
    for col in ("p_did", "p_typical"):
        tests.loc[units_only, f"{col}_holm"] = holm(tests.loc[units_only, col].to_numpy(float))
    ctx.store.write(NAME, "negativity", pd.DataFrame(neg_rows))
    ctx.store.write(NAME, "outlet_gaps", pd.concat(gap_rows, ignore_index=True))
    ctx.store.write(NAME, "tests", tests)
    mt = ctx.data.mentions(primary, include_controls=True)
    mt = mt[mt["article_id"].isin(controls)]
    mt = mt.assign(selection=mt["passage_id"].map(passages.set_index("passage_id")["selection"]))
    topic_spec = ctx.settings.spec("main")
    mt = U.with_units(mt, ctx.taxonomy, topic_spec)
    topic_units = U.reporting_units(ctx.taxonomy, topic_spec)
    mt = mt[mt["unit"].isin(topic_units)]
    ctx.store.write(
        NAME, "topics", topic_agreement(mt, topic_units, topic_spec.min_outlet_articles, s.permutations, ctx.seed)
    )
    overall = tests[tests["unit"] == ALL].iloc[0]
    return {
        "articles_with_controls": len(controls),
        "did_all_units": round(float(overall["did"]), 4) if pd.notna(overall["did"]) else None,
        "p_did_all_units": float(overall["p_did"]) if pd.notna(overall["p_did"]) else None,
        "typical_all_units": round(float(overall["typical"]), 4) if pd.notna(overall["typical"]) else None,
        "p_typical_all_units": float(overall["p_typical"]) if pd.notna(overall["p_typical"]) else None,
        "groups": [g for g in GROUPS if g in set(passages["group"])],
    }


def missing(ctx: Context) -> str | None:
    if not ctx.data.has(S.PASSAGES):
        return "no passages.csv"
    if not ctx.data.has(S.MENTIONS, ctx.settings.models.primary):
        return f"no mentions_{ctx.settings.models.primary}.csv"
    p = ctx.data.passages(include_controls=True)
    if "selection" not in p.columns or not (p["selection"] == S.RANDOM).any():
        return "no random control passages ([annotation.passages] random_control_share = 0)"
    return None
