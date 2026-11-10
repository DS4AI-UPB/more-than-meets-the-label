"""What the outlet-level conclusions depend on."""

from __future__ import annotations

import numpy as np
import pandas as pd
from outletwise.betabinomial import betabinomial_bootstrap_test, betabinomial_test
from outletwise.clustering import diagnostics, variance_partition
from outletwise.glmm import binomial_glmm
from outletwise.multiple import holm
from outletwise.outlet_level import OutletCounts, wild_cluster_test

from rona_outlets.analyses import units as U
from rona_outlets.analyses.base import Context
from rona_outlets.analyses.estimands import outlet_tests
from rona_outlets.config import OutletTestSettings, Specification
from rona_outlets.data import schema as S
from rona_outlets.data.loaders import publication_dates
from rona_outlets.outlets import RELIABLE, UNRELIABLE

NAME = "robustness"


def measures(m: pd.DataFrame, art: pd.DataFrame, units: tuple[str, ...], spec: Specification) -> list[tuple]:
    out = []
    for unit in units:
        out.append((unit, "article share", U.counts(U.article_counts(art, unit), spec.min_outlet_articles)))
        out.append((unit, "negative share", U.counts(U.negative_counts(m, unit), spec.min_outlet_mentions)))
    return out


def holm_by_measure(t: pd.DataFrame, p_col: str, out_col: str, residual: frozenset = frozenset()) -> pd.DataFrame:
    t[out_col] = np.nan
    for measure in t["measure"].unique():
        sel = t["measure"] == measure
        if measure == "negative share":
            sel &= ~t["unit"].isin(residual)
        if sel.any():
            t.loc[sel, out_col] = holm(t.loc[sel, p_col].to_numpy())
    return t


def _tests(
    items: list[tuple], n_perm: int, seed: int, residual: frozenset = frozenset(), exact: bool = False
) -> pd.DataFrame:
    s = OutletTestSettings(permutations=n_perm, bootstrap=0, exact=exact)
    rows = []
    for unit, measure, c in items:
        row = {
            "unit": unit,
            "measure": measure,
            "outlets_a": c.n_a,
            "outlets_b": c.n_b,
            "effect": np.nan,
            "p": np.nan,
            "effect_pooled": np.nan,
            "p_pooled": np.nan,
        }
        if c.testable():
            r = outlet_tests(c, s, seed, intervals=False)
            row.update(
                effect=r["mean_diff"],
                p=r["p_mean_student"],
                effect_pooled=r["pooled_diff"],
                p_pooled=r["p_pooled_student"],
            )
        rows.append(row)
    t = pd.DataFrame(rows)
    holm_by_measure(t, "p", "p_holm", residual)
    return holm_by_measure(t, "p_pooled", "p_pooled_holm", residual)


def jackknife(
    items: list[tuple], n_perm: int, seed: int, residual: frozenset = frozenset(), exact: bool = False
) -> pd.DataFrame:
    full = _tests(items, n_perm, seed, residual, exact)
    outlets = sorted({o for _, _, c in items for o in c.outlet})
    runs = []
    for o in outlets:
        # an outlet below a measure's minimum volume is absent from that measure's counts: leaving it out is then a
        # no-op (the run repeats the full-sample test), as in the in-repo stats package that produced the results,
        # whereas outletwise >= 0.3 raises on an unknown outlet
        left = [(u, ms, c.without(o) if o in set(c.outlet) else c) for u, ms, c in items]
        runs.append(_tests(left, n_perm, seed, residual, exact).assign(left_out=o))
    runs = pd.concat(runs, ignore_index=True)
    rows = []
    for (unit, measure), g in runs.groupby(["unit", "measure"], sort=False):
        f = full[(full["unit"] == unit) & (full["measure"] == measure)].iloc[0]
        g = g.dropna(subset=["p_holm"])
        if not len(g):
            continue
        worst = g.loc[g["p_holm"].idxmax()]
        rows.append(
            {
                "unit": unit,
                "measure": measure,
                "effect": f["effect"],
                "p_holm": f["p_holm"],
                "runs": len(g),
                "runs_holm_significant": int((g["p_holm"] < 0.05).sum()),
                "max_p_holm": worst["p_holm"],
                "max_p_holm_without": worst["left_out"],
                "min_p_holm": g["p_holm"].min(),
                "sign_changes": int((np.sign(g["effect"]) != np.sign(f["effect"])).sum()),
            }
        )
    return pd.DataFrame(rows)


def leave_two_out(items: list[tuple], units: tuple[str, ...], n_perm: int, seed: int, exact: bool = False) -> pd.DataFrame:
    from itertools import combinations

    rows = []
    for unit, measure, c in items:
        if unit not in units or not c.testable():
            continue
        s = OutletTestSettings(permutations=n_perm, bootstrap=0, exact=exact)
        full = outlet_tests(c, s, seed, intervals=False)
        runs = []
        for a, b in combinations(sorted(c.outlet[c.is_b]), 2):
            d = c.without(a).without(b)
            if d.testable():
                r = outlet_tests(d, s, seed, intervals=False)
                runs.append((a, b, r["mean_diff"], r["p_mean_student"]))
        if not runs:
            continue
        worst = max(runs, key=lambda x: x[3])
        sign = np.sign(full["mean_diff"])
        rows.append(
            {
                "unit": unit,
                "measure": measure,
                "effect": full["mean_diff"],
                "p": full["p_mean_student"],
                "pairs": len(runs),
                "pairs_p_below_05": sum(r[3] < 0.05 for r in runs),
                "max_p": worst[3],
                "max_p_without": f"{worst[0]} + {worst[1]}",
                "min_effect": min(r[2] for r in runs),
                "sign_changes": sum(np.sign(r[2]) != sign for r in runs),
            }
        )
    return pd.DataFrame(rows)


def regrouped(df: pd.DataFrame, groups: dict[str, str]) -> pd.DataFrame:
    return df[df["outlet"].isin(groups)].assign(group=lambda d: d["outlet"].map(groups))


def clustering(items: list[tuple], reps: int, seed: int, residual: frozenset = frozenset()) -> pd.DataFrame:
    rows = []
    for unit, measure, c in items:
        if not len(c):
            continue
        row = {"unit": unit, "measure": measure, **diagnostics(c)}
        row.update({k: v for k, v in wild_cluster_test(c, reps, seed).items() if k in ("diff", "t", "p_wild")})
        rows.append(row)
    t = pd.DataFrame(rows)
    return holm_by_measure(t, "p_wild", "p_wild_holm", residual) if len(t) else t


def partition(items: list[tuple], seed: int) -> pd.DataFrame:
    rows = [
        {"unit": unit, "measure": measure, **variance_partition(c, seed=seed)} for unit, measure, c in items if len(c)
    ]
    return pd.DataFrame(rows)


def glmm(items: list[tuple], residual: frozenset = frozenset()) -> pd.DataFrame:
    rows = []
    for unit, measure, c in items:
        if not len(c):
            continue
        rows.append({"unit": unit, "measure": measure, **binomial_glmm(c.k, c.n, c.is_b)})
    t = pd.DataFrame(rows)
    return holm_by_measure(t, "p_lrt", "p_lrt_holm", residual) if len(t) else t


def betabinomial(
    items: list[tuple], residual: frozenset = frozenset(), reps: int = 999, seed: int = 13
) -> pd.DataFrame:
    rows = []
    for unit, measure, c in items:
        if not len(c):
            continue
        row = {"unit": unit, "measure": measure, "outlets_a": c.n_a, "outlets_b": c.n_b, **betabinomial_test(c)}
        if reps > 0:
            row["p_boot"] = betabinomial_bootstrap_test(c, reps, seed)["p_boot"]
        rows.append(row)
    t = pd.DataFrame(rows)
    if not len(t):
        return t
    holm_by_measure(t, "p", "p_holm", residual)
    return holm_by_measure(t, "p_boot", "p_boot_holm", residual) if "p_boot" in t else t


def fixed_outlets(items: list[tuple], residual: frozenset = frozenset()) -> pd.DataFrame:
    from scipy import stats as sps

    rows = []
    for unit, measure, c in items:
        row = {
            "unit": unit,
            "measure": measure,
            "outlets_a": c.n_a,
            "outlets_b": c.n_b,
            "diff": np.nan,
            "se_within": np.nan,
            "p": np.nan,
        }
        if c.testable():
            s_ = c.shares
            v = s_ * (1 - s_) / np.maximum(c.n - 1, 1)
            se = float(np.sqrt(v[c.is_b].sum() / c.n_b**2 + v[~c.is_b].sum() / c.n_a**2))
            d = c.mean_difference()
            row.update(diff=d, se_within=se, p=float(2 * sps.norm.sf(abs(d) / se)) if se > 0 else np.nan)
        rows.append(row)
    t = pd.DataFrame(rows)
    return holm_by_measure(t, "p", "p_holm", residual) if len(t) else t


def thresholds(
    items: list[tuple],
    minimums: tuple[int, ...],
    n_perm: int,
    seed: int,
    residual: frozenset = frozenset(),
    exact: bool = False,
) -> pd.DataFrame:
    parts = [
        _tests([(u, ms, c.at_least(k)) for u, ms, c in items], n_perm, seed, residual, exact).assign(min_units=k)
        for k in minimums
    ]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def tipping(items: list[tuple], n_perm: int, seed: int, exact: bool = False) -> pd.DataFrame:
    from rona_outlets.analyses.estimands import outlet_tests

    s = OutletTestSettings(permutations=n_perm, bootstrap=0, exact=exact)
    rows = []
    for unit, measure, c in items:
        row = {
            "unit": unit,
            "measure": measure,
            "diff": np.nan,
            "p": np.nan,
            "r_zero": np.nan,
            "r_not_significant": np.nan,
        }
        if not c.testable():
            rows.append(row)
            continue
        sh = c.shares
        mb, ma = float(np.mean(sh[c.is_b])), float(np.mean(sh[~c.is_b]))
        p0 = outlet_tests(c, s, seed, intervals=False)["p_mean_student"]
        row.update(diff=mb - ma, p=p0, r_zero=mb / ma if ma > 0 else np.nan)
        if p0 < 0.05:
            step = -0.005 if mb < ma else 0.005
            r = 1.0
            while 0.2 < r < 5:
                r += step
                k = np.where(c.is_b, np.minimum(c.k / r, c.n), c.k)
                p_r = outlet_tests(OutletCounts(c.outlet, k, c.n, c.is_b), s, seed, intervals=False)["p_mean_student"]
                if p_r >= 0.05:
                    row["r_not_significant"] = round(r, 3)
                    break
        rows.append(row)
    return pd.DataFrame(rows)


def month_adjusted(items: list[tuple], monthly: list[tuple]) -> list[tuple]:
    """The measures with every outlet's share adjusted for the news cycle of the months it was collected in."""
    by_key = {(u, ms): f for u, ms, f in monthly}
    out = []
    for unit, measure, c in items:
        f = by_key.get((unit, measure))
        if f is None or not len(c) or f.empty:
            out.append((unit, measure, c))
            continue
        month = f.groupby("month")[["k", "n"]].sum()
        s_t = month["k"] / month["n"]
        overall = month["k"].sum() / month["n"].sum()
        f = f.assign(s_t=f["month"].map(s_t))
        expected = (f["n"] * f["s_t"]).groupby(f["outlet"]).sum() / f.groupby("outlet")["n"].sum()
        exp_i = expected.reindex(c.outlet).to_numpy(float)
        s_adj = np.clip(c.shares - np.nan_to_num(exp_i, nan=overall) + overall, 0, 1)
        out.append((unit, measure, OutletCounts(c.outlet, s_adj * c.n, c.n, c.is_b)))
    return out


def monthly_counts(m: pd.DataFrame, art: pd.DataFrame, units: tuple[str, ...], month_of: pd.Series) -> list[tuple]:
    a = art.assign(month=art["article_id"].map(month_of)).dropna(subset=["month"])
    mm = m.assign(month=m["article_id"].map(month_of)).dropna(subset=["month"])
    out = []
    for unit in units:
        fa = (
            a.assign(k=(a["unit"] == unit).astype(int))
            .groupby(["outlet", "month"])
            .agg(k=("k", "sum"), n=("article_id", "size"))
            .reset_index()
        )
        g = mm[mm["unit"] == unit]
        fm = (
            g.assign(k=(g["polarity"] == "negative").astype(int))
            .groupby(["outlet", "month"])
            .agg(k=("k", "sum"), n=("k", "size"))
            .reset_index()
        )
        out += [(unit, "article share", fa), (unit, "negative share", fm)]
    return out


def common_window(
    m: pd.DataFrame, art: pd.DataFrame, articles: pd.DataFrame, window: tuple[str, str], crawl_dated: set[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = publication_dates(articles)
    inside = articles.loc[(d >= window[0]) & (d <= window[1]) & ~articles["outlet"].isin(crawl_dated), "article_id"]
    keep = set(inside)
    return m[m["article_id"].isin(keep)], art[art["article_id"].isin(keep)]


def run(ctx: Context) -> dict:
    primary, r = ctx.settings.models.primary, ctx.settings.robustness
    ex = ctx.settings.outlet_tests.exact
    spec = ctx.settings.spec(r.specification)
    tax = ctx.taxonomy
    units = U.reporting_units(tax, spec)
    passages = ctx.data.optional_passages()
    if spec.fallback_to_suggested and passages is None:
        return {"skipped": "passages.csv needed for the specification's fallback_to_suggested"}
    m = U.spec_mentions(ctx.data.mentions(primary), tax, spec)
    art = U.spec_articles(m, units, passages, spec, tax)
    items = measures(m, art, units, spec)
    residual = frozenset(tax.residual)
    ctx.store.write(NAME, "jackknife", jackknife(items, r.jackknife_permutations, ctx.seed, residual, ex))
    if r.leave_two_out:
        ctx.store.write(
            NAME, "leave_two_out", leave_two_out(items, tuple(r.leave_two_out), r.jackknife_permutations, ctx.seed, ex)
        )
    ctx.store.write(NAME, "clustering", clustering(items, r.wild_bootstrap, ctx.seed, residual))
    ctx.store.write(NAME, "glmm", glmm(items, residual))
    ctx.store.write(NAME, "betabinomial", betabinomial(items, residual, r.betabinomial_bootstrap, ctx.seed))
    ctx.store.write(NAME, "fixed_outlets", fixed_outlets(items, residual))
    if r.thresholds:
        n_perm = ctx.settings.outlet_tests.permutations
        ctx.store.write(NAME, "thresholds", thresholds(items, tuple(r.thresholds), n_perm, ctx.seed, residual, ex))
    ctx.store.write(NAME, "tipping", tipping(items, r.jackknife_permutations, ctx.seed, ex))
    ctx.store.write(NAME, "variance_partition", partition(items, ctx.seed))
    if r.common_window and ctx.data.has(S.ARTICLES):
        crawl = set(ctx.registry.flagged("crawl_dated")) if "crawl_dated" in ctx.registry.table else set()
        mw, aw = common_window(m, art, ctx.data.articles(), tuple(r.common_window), crawl)
        t = _tests(measures(mw, aw, units, spec), ctx.settings.outlet_tests.permutations, ctx.seed, residual, ex)
        ctx.store.write(NAME, "common_window", t.assign(window=" .. ".join(r.common_window), articles=len(aw)))
    if r.month_adjusted and ctx.data.has(S.ARTICLES):
        a = ctx.data.articles()
        d = publication_dates(a)
        crawl = set(ctx.registry.flagged("crawl_dated")) if "crawl_dated" in ctx.registry.table else set()
        month_of = pd.Series(d.dt.strftime("%Y-%m").to_numpy(), index=a["article_id"].to_numpy())
        month_of = month_of[~a["outlet"].isin(crawl).to_numpy()].dropna()
        adj = month_adjusted(items, monthly_counts(m, art, units, month_of))
        t = _tests(adj, ctx.settings.outlet_tests.permutations, ctx.seed, residual, ex)
        ctx.store.write(NAME, "month_adjusted", t)
    rows = []
    if r.group_definitions:
        full = ctx.data.with_all_outlets()
        m_all = U.spec_mentions(full.mentions(primary), tax, spec)
        p_all = full.optional_passages()
        art_all = U.spec_articles(m_all, units, p_all, spec, tax)
    for d in r.group_definitions:
        groups = ctx.registry.regroup(d.reliable, d.unreliable)
        mm, aa = regrouped(m_all, groups), regrouped(art_all, groups)
        t = _tests(measures(mm, aa, units, spec), ctx.settings.outlet_tests.permutations, ctx.seed, residual, ex)
        present = set(m_all["outlet"])
        rows.append(
            t.assign(
                definition=d.name,
                reliable_outlets=sum(v == RELIABLE and o in present for o, v in groups.items()),
                unreliable_outlets=sum(v == UNRELIABLE and o in present for o, v in groups.items()),
            )
        )
    if rows:
        ctx.store.write(NAME, "group_definitions", pd.concat(rows, ignore_index=True))
    return {"specification": spec.name, "group_definitions": len(rows)}
