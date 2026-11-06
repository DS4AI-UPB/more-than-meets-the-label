"""RQ2 by theme: every theme of every system is tested at the outlet level."""

from __future__ import annotations

import numpy as np
import pandas as pd
from outletwise.multiple import holm
from outletwise.outlet_level import OutletCounts

from rona_outlets.analyses import units as U
from rona_outlets.analyses.base import Context
from rona_outlets.analyses.estimands import P_COLUMNS
from rona_outlets.analyses.estimands import outlet_tests as estimand_tests
from rona_outlets.data import schema as S
from rona_outlets.outlets import GROUPS
from rona_outlets.text.normalize import target_key
from rona_outlets.themes.fit import folder, mentions_digest
from rona_outlets.utils.hashing import file_digest
from rona_outlets.utils.io import read_json

NAME = "themes"


def outlet_tests(c: OutletCounts, ctx: Context, prefix: str) -> dict:
    return {f"{prefix}_{k}": v for k, v in estimand_tests(c, ctx.settings.outlet_tests, ctx.seed).items()}


def support(rows: pd.DataFrame, units) -> pd.DataFrame:
    out = pd.DataFrame(index=pd.Index(list(units), name="unit"))
    out["count"] = rows["unit"].value_counts().reindex(out.index, fill_value=0).astype(int)
    outlets = rows.groupby(["unit", "group"])["outlet"].nunique().unstack(fill_value=0)
    for g in GROUPS:
        col = outlets[g] if g in outlets.columns else pd.Series(dtype=int)
        out[f"outlets_{g}"] = col.reindex(out.index, fill_value=0).astype(int)
    return out


def why_untested(row: pd.Series, share: float, t) -> str:
    if share <= 0:
        return "no article or mention"
    if share < t.min_share:
        return f"share below {t.min_share:.0%}"
    if row["count"] < t.min_count:
        return f"fewer than {t.min_count} articles or mentions"
    if min(row[f"outlets_{g}"] for g in GROUPS) < t.min_outlets:
        return f"in fewer than {t.min_outlets} outlets of a group"
    return ""


def test_units(
    articles: pd.DataFrame,
    mentions: pd.DataFrame | None,
    selected: list,
    ctx: Context,
    fractional: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """articles: article_id, outlet, group, unit (dominant); mentions: outlet, group, unit, polarity."""
    spec = ctx.settings.spec(ctx.settings.robustness.specification)
    rows = []
    for unit in selected:
        row = {"unit": unit}
        for g in GROUPS:
            d = articles[articles["group"] == g]
            row[f"article_share_{g}"] = (d["unit"] == unit).mean() if len(d) else np.nan
        row.update(outlet_tests(U.counts(U.article_counts(articles, unit), spec.min_outlet_articles), ctx, "topic"))
        if fractional is not None and unit in fractional.columns:
            f = fractional.groupby("outlet").agg(k=(unit, "sum"), n=(unit, "size"), group=("group", "first"))
            c = U.counts(f.reset_index(), spec.min_outlet_articles)
            row.update(
                {k: v for k, v in outlet_tests(c, ctx, "fractional").items() if "_r" in k or "_p" in k or "mean" in k}
            )
        if mentions is not None and len(mentions):
            m = mentions[mentions["unit"] == unit]
            for g in GROUPS:
                d = m[m["group"] == g]
                row[f"negative_share_{g}"] = (d["polarity"] == "negative").mean() if len(d) else np.nan
            tone = outlet_tests(U.counts(U.negative_counts(mentions, unit), spec.min_outlet_mentions), ctx, "tone")
            if min(tone.get("tone_outlets_a", 0), tone.get("tone_outlets_b", 0)) < ctx.settings.themes.min_outlets:
                tone = {k: (v if k in ("tone_outlets_a", "tone_outlets_b") else np.nan) for k, v in tone.items()}
            row.update(tone)
        rows.append(row)
    t = pd.DataFrame(rows)
    ends = tuple(f"_{c}" for c in P_COLUMNS)
    for col in [c for c in t.columns if c.endswith(ends)]:
        t[f"{col}_holm"] = holm(t[col].to_numpy()) if len(t) else []
    return t


def _outlet_shares(articles: pd.DataFrame, units: list) -> pd.DataFrame:
    t = pd.crosstab([articles["group"], articles["outlet"]], articles["unit"], normalize="index")
    return t.reindex(columns=units, fill_value=0).reset_index()


def categories(ctx: Context, mentions: pd.DataFrame) -> dict:
    tax = ctx.taxonomy
    cats = list(tax.category_ids)
    m = mentions[mentions["category"].isin(cats)].assign(unit=lambda d: d["category"])
    share = m["unit"].value_counts().reindex(cats, fill_value=0) / max(len(mentions), 1)
    arts = U.article_units(m, tuple(cats))
    labels = {c: tax.name(c) for c in cats}
    return {"units": share, "labels": labels, "articles": arts, "mentions": m, "basis": "mentions"}


def _stale(d, source, digest: str | None = None) -> str | None:
    q = read_json(d / "quality.json") or {}
    made = (q.get("input") or {}).get("sha256")
    if made and source.exists() and made != (digest or file_digest(source)):
        return f"{d.name} was fitted on another {source.name}: run `rona-outlets themes {d.name}` again"
    return None


def targets(ctx: Context, mentions: pd.DataFrame) -> dict | str:
    d = folder(ctx.settings, "targets")
    if not (d / "keys.csv").exists():
        return f"no {d}/keys.csv: run `rona-outlets themes targets`"
    fitted_on = ctx.data.with_all_outlets().mentions(ctx.settings.models.primary)
    stale = _stale(d, ctx.data.path(S.MENTIONS, ctx.settings.models.primary), mentions_digest(fitted_on))
    if stale:
        return stale
    keys = pd.read_csv(d / "keys.csv", dtype={"key": str}, keep_default_na=False)
    themes = pd.read_csv(d / "themes.csv")
    theme_of = dict(zip(keys["key"], keys["theme"]))
    m = mentions.assign(unit=mentions["target"].map(target_key).map(theme_of))
    covered = m[m["unit"].notna()].assign(unit=lambda x: x["unit"].astype(int))
    share = covered["unit"].value_counts().reindex(themes["theme"], fill_value=0) / max(len(mentions), 1)
    arts = U.article_units(covered, tuple(themes["theme"]))
    return {
        "units": share,
        "labels": dict(zip(themes["theme"], themes["label"])),
        "articles": arts,
        "mentions": covered,
        "basis": "mentions",
        "quality": read_json(d / "quality.json"),
    }


def topics(ctx: Context, system: str, mentions: pd.DataFrame | None) -> dict | str:
    d = folder(ctx.settings, system)
    if not (d / "assignments.csv").exists():
        return f"no {d}/assignments.csv: run `rona-outlets themes {system}`"
    stale = _stale(d, ctx.data.path(S.ARTICLES))
    if stale:
        return stale
    a = pd.read_csv(d / "assignments.csv", dtype={"article_id": str})
    table = pd.read_csv(d / "topics.csv")
    groups = ctx.registry.groups()
    art = ctx.data.articles()[["article_id", "outlet"]]
    a = a.merge(art, on="article_id", how="inner")
    a["group"] = a["outlet"].map(groups)
    a = a[a["group"].notna() & (a["topic"] >= 0)].rename(columns={"topic": "unit"})
    share = a["unit"].value_counts(normalize=True).reindex(table["topic"], fill_value=0)
    fractional = None
    if (d / "distribution.npy").exists():
        dist = np.load(d / "distribution.npy").astype(np.float32)
        full = pd.read_csv(d / "assignments.csv", usecols=["article_id"], dtype=str)
        frac = pd.DataFrame(dist, columns=table["topic"].tolist())
        frac["article_id"] = full["article_id"]
        fractional = frac.merge(a[["article_id", "outlet", "group"]], on="article_id")
    m = None
    if mentions is not None:
        m = mentions.merge(a[["article_id", "unit"]], on="article_id")
    return {
        "units": share,
        "labels": dict(zip(table["topic"], table["label"])),
        "articles": a,
        "mentions": m,
        "basis": "articles",
        "fractional": fractional,
        "quality": read_json(d / "quality.json"),
        "table": table,
    }


def run(ctx: Context) -> dict:
    t = ctx.settings.themes
    primary = ctx.settings.models.primary
    mentions = ctx.data.mentions(primary) if ctx.data.has(S.MENTIONS, primary) else None
    overview, summary = [], {}
    for system in t.systems:
        if system == "categories":
            got = categories(ctx, mentions) if mentions is not None else f"no mentions_{primary}.csv"
        elif system == "targets":
            got = targets(ctx, mentions) if mentions is not None else f"no mentions_{primary}.csv"
        elif ctx.data.has(S.ARTICLES):
            got = topics(ctx, system, mentions)
        else:
            got = "no articles.csv"
        if isinstance(got, str):
            overview.append({"system": system, "status": got})
            continue
        share = got["units"]
        sup = support(got["mentions"] if got["basis"] == "mentions" else got["articles"], share.index)
        reasons = {u: why_untested(sup.loc[u], v, t) for u, v in share.items()}
        selected = [u for u in share.index if not reasons[u]]
        units = pd.DataFrame(
            {
                "unit": share.index,
                "label": [got["labels"].get(u, str(u)) for u in share.index],
                "share": share.to_numpy(),
                "basis": got["basis"],
                "count": sup["count"].to_numpy(),
                **{f"outlets_{g}": sup[f"outlets_{g}"].to_numpy() for g in GROUPS},
                "selected": [u in selected for u in share.index],
                "not_tested": [reasons[u] for u in share.index],
            }
        ).sort_values("share", ascending=False)
        ctx.store.write(NAME, f"{system}_units", units)
        tests = test_units(got["articles"], got["mentions"], selected, ctx, got.get("fractional"))
        if len(tests):
            labels = got["labels"]
            tests.insert(1, "label", [labels.get(u, str(u)) for u in tests["unit"]])
            tests.insert(2, "share", tests["unit"].map(share))
        ctx.store.write(NAME, f"{system}_tests", tests)
        ctx.store.write(NAME, f"{system}_outlet_shares", _outlet_shares(got["articles"], selected))
        q = got.get("quality") or {}
        overview.append(
            {
                "system": system,
                "status": "ok",
                "units": len(share),
                "selected": len(selected),
                "selected_coverage": float(share[share.index.isin(selected)].sum()),
                "basis": got["basis"],
                **{k: q.get(k) for k in ("npmi_mean", "diversity", "stability_ari", "coverage", "silhouette")},
            }
        )
        sig = (
            tests.loc[tests.get("topic_p_mean_student_holm", pd.Series(dtype=float)) < 0.05, "unit"].tolist()
            if len(tests)
            else []
        )
        summary[system] = {"selected": len(selected), "topic_significant": len(sig)}
    ctx.store.write(NAME, "overview", pd.DataFrame(overview))
    return summary or {"skipped": "no theme system available"}


def missing(ctx: Context) -> str | None:
    primary = ctx.settings.models.primary
    if ctx.data.has(S.MENTIONS, primary):
        return None
    fitted = [s for s in ctx.settings.themes.systems if (folder(ctx.settings, s) / "assignments.csv").exists()]
    return None if fitted and ctx.data.has(S.ARTICLES) else f"no mentions_{primary}.csv and no fitted topic model"
