"""The outlet-level tests repeated with every measuring model."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats

from rona_outlets.analyses import tone, topics
from rona_outlets.analyses.base import Context
from rona_outlets.data import schema as S

NAME = "models"
ALPHA = 0.05


def source_order(available: list[str], primary: str, configured: list[str]) -> list[str]:
    ordered = [primary] + [s for s in configured if s != primary] + sorted(set(available) - set(configured))
    return [s for s in dict.fromkeys(ordered) if s in available]


def long_table(results: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for src, r in results.items():
        for _, t in r["topics"].iterrows():
            rows.append(
                {
                    "source": src,
                    "unit": t["unit"],
                    "name": t["name"],
                    "measure": "article share",
                    "effect": t.get("mean_diff", t["r"]),
                    "ci_low": t.get("mean_ci_low", np.nan),
                    "ci_high": t.get("mean_ci_high", np.nan),
                    "p": t.get("p_mean_student", t["p"]),
                    "p_holm": t.get("p_mean_student_holm", t["p_holm"]),
                    "pooled_effect": t.get("pooled_diff"),
                    "p_pooled_holm": t.get("p_pooled_student_holm"),
                    "outlets_a": t["outlets_a"],
                    "outlets_b": t["outlets_b"],
                    "share_a": t.get("share_reliable"),
                    "share_b": t.get("share_unreliable"),
                    "odds_ratio": np.nan,
                }
            )
        for _, t in r["tone"].iterrows():
            rows.append(
                {
                    "source": src,
                    "unit": t["unit"],
                    "name": t["name"],
                    "measure": "negative share",
                    "effect": t.get("mean_diff", t.get("pooled_diff")),
                    "ci_low": t.get("mean_ci_low", t.get("ci_low")),
                    "ci_high": t.get("mean_ci_high", t.get("ci_high")),
                    "p": t.get("p_mean_student", t.get("p_permutation")),
                    "p_holm": t.get("p_mean_student_holm", t.get("p_permutation_holm")),
                    "pooled_effect": t.get("pooled_diff"),
                    "p_pooled_holm": t.get("p_pooled_student_holm"),
                    "outlets_a": t["outlets_a"],
                    "outlets_b": t["outlets_b"],
                    "share_a": t.get("mention_share_a"),
                    "share_b": t.get("mention_share_b"),
                    "odds_ratio": t.get("mention_odds_ratio"),
                }
            )
    out = pd.DataFrame(rows)
    out["significant"] = out["p_holm"] < ALPHA
    return out


def consistency(long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (unit, measure), g in long.groupby(["unit", "measure"], sort=False):
        g = g[g["effect"].notna()]
        row = {
            "unit": unit,
            "name": g["name"].iloc[0] if len(g) else unit,
            "measure": measure,
            "sources": len(g),
            "same_direction": None,
            "significant_in": 0,
            "intervals_overlap": None,
        }
        if len(g):
            e = g["effect"].to_numpy(float)
            row["same_direction"] = bool((e > 0).all() or (e < 0).all())
            row["significant_in"] = int(g["significant"].sum())
            known = g.dropna(subset=["ci_low", "ci_high"])
            row["intervals_overlap"] = (
                bool(known["ci_low"].max() <= known["ci_high"].min())
                if measure == "negative share" and len(known) == len(g)
                else None
            )
        rows.append(row)
    return pd.DataFrame(rows)


def correlations(long: pd.DataFrame) -> pd.DataFrame:
    neg = long[long["measure"] == "negative share"]
    diff = neg.pivot(index="unit", columns="source", values="effect")
    lor = np.log(neg.pivot(index="unit", columns="source", values="odds_ratio").astype(float))
    rows = []
    for a, b in itertools.combinations(diff.columns, 2):
        for what, t in (("difference (pp)", diff), ("log odds ratio", lor)):
            x = t[[a, b]].dropna()
            rows.append(
                {
                    "source_a": a,
                    "source_b": b,
                    "quantity": what,
                    "units": len(x),
                    "pearson_r": stats.pearsonr(x[a], x[b])[0] if len(x) >= 3 else np.nan,
                }
            )
    return pd.DataFrame(rows)


def common_articles(ctx: Context, sources: list[str]) -> set:
    sets = []
    for src in sources:
        if ctx.data.has(S.ANNOTATED, src):
            sets.append(set(ctx.data.annotated(src)["article_id"]))
        else:
            sets.append(set(ctx.data.mentions(src)["article_id"]))
    return set.intersection(*sets) if sets else set()


def run(ctx: Context) -> dict:
    ms = ctx.settings.models
    sources = source_order(ctx.data.sources, ms.primary, list(ms.names))
    if not sources:
        return {"skipped": "no mentions_<source>.csv"}
    spec = ctx.settings.spec(ms.specification)
    common = common_articles(ctx, sources) if len(sources) > 1 else None
    results, counts = {}, []
    for src in sources:
        mentions = ctx.data.mentions(src)
        if common is not None:
            mentions = mentions[mentions["article_id"].isin(common)]
        tp, tn = topics.analyse(mentions, None, ctx, spec), tone.analyse(mentions, ctx, spec)
        results[src] = {"topics": tp["tests"], "tone": tn["tests"]}
        counts += [
            tp["outlet_counts"]
            .rename(columns={"in_unit": "k", "articles": "n"})
            .assign(measure="article share", source=src),
            tn["outlet_counts"]
            .rename(columns={"negative": "k", "mentions": "n"})
            .assign(measure="negative share", source=src),
        ]
    long = long_table(results)
    cons = consistency(long)
    ctx.store.write(NAME, "effects", long)
    ctx.store.write(NAME, "outlet_counts", pd.concat(counts, ignore_index=True))
    ctx.store.write(NAME, "consistency", cons)
    if len(sources) > 1:
        ctx.store.write(NAME, "correlations", correlations(long))
    main_name = ctx.settings.topics.specifications[0]
    if main_name != spec.name and ctx.data.has(S.MENTIONS, ms.primary):
        main_spec = ctx.settings.spec(main_name)
        passages = ctx.data.optional_passages()
        if passages is not None or not main_spec.fallback_to_suggested:
            main = topics.analyse(ctx.data.mentions(ms.primary), passages, ctx, main_spec)["tests"]
            ctx.store.write(NAME, "topic_specifications", specification_table(main, main_name, long))
    return {
        "sources": sources,
        "common_articles": len(common) if common is not None else None,
        "same_direction": int(cons["same_direction"].fillna(False).sum()),
        "comparisons": len(cons),
        "significant_with_all": int((cons["significant_in"] == len(sources)).sum()),
    }


def specification_table(main: pd.DataFrame, main_name: str, long: pd.DataFrame) -> pd.DataFrame:
    shares = long[long["measure"] == "article share"]
    cols = ["mean_diff", "p_mean_student", "p_mean_student_holm"] if "mean_diff" in main else ["r", "p", "p_holm"]
    out = main[["unit", "name", *cols]].rename(
        columns={cols[0]: f"{main_name}_r", cols[1]: f"{main_name}_p", cols[2]: f"{main_name}_p_holm"}
    )
    for src, g in shares.groupby("source", sort=False):
        out = out.merge(
            g[["unit", "effect", "p", "p_holm"]].rename(
                columns={"effect": f"{src}_r", "p": f"{src}_p", "p_holm": f"{src}_p_holm"}
            ),
            on="unit",
            how="inner",
        )
    srcs = list(dict.fromkeys(shares["source"]))
    signs = out[[f"{main_name}_r"] + [f"{s}_r" for s in srcs]].to_numpy(float)
    out["same_direction_all"] = (signs > 0).all(axis=1) | (signs < 0).all(axis=1)
    out[f"holm_significant_{main_name}"] = out[f"{main_name}_p_holm"] < ALPHA
    out["holm_significant_sources"] = sum((out[f"{s}_p_holm"] < ALPHA).astype(int) for s in srcs)
    out["nominal_significant_sources"] = sum((out[f"{s}_p"] < ALPHA).astype(int) for s in srcs)
    return out
