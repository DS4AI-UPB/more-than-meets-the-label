"""The corpus and the annotated articles: how concentrated each group is in a few outlets."""

from __future__ import annotations

import pandas as pd
from outletwise.effects import effective_number

from rona_outlets.analyses.base import Context
from rona_outlets.data import schema as S
from rona_outlets.data.loaders import publication_dates
from rona_outlets.outlets import GROUPS

NAME = "composition"


def group_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Per group: outlets, articles, tokens, word-count distribution, largest outlet share, effective outlets."""
    rows = []
    for g in GROUPS:
        d = df[df["group"] == g]
        if not len(d):
            continue
        counts = d["outlet"].value_counts()
        w = pd.to_numeric(d["word_count"], errors="coerce")
        rows.append(
            {
                "group": g,
                "outlets": int(d["outlet"].nunique()),
                "articles": len(d),
                "tokens_millions": w.sum() / 1e6,
                "words_mean": w.mean(),
                "words_median": w.median(),
                "words_p5": w.quantile(0.05),
                "words_p95": w.quantile(0.95),
                "largest_outlet": counts.index[0],
                "largest_outlet_share": counts.iloc[0] / counts.sum(),
                "effective_outlets": effective_number(counts.to_numpy()),
            }
        )
    return pd.DataFrame(rows)


def outlet_profile(df: pd.DataFrame, crawl_dated: set[str]) -> pd.DataFrame:
    d = df.assign(month=publication_dates(df).dt.to_period("M"))
    prof = (
        d.groupby(["group", "outlet"])
        .agg(
            articles=("article_id", "size"),
            median_words=("word_count", "median"),
            months=("month", "nunique"),
            short_share=("word_count", lambda w: (w < 100).mean()),
            long_share=("word_count", lambda w: (w > 2000).mean()),
        )
        .reset_index()
        .sort_values(["group", "articles"], ascending=[True, False])
    )
    prof["crawl_dated"] = prof["outlet"].isin(crawl_dated)
    prof.loc[prof["crawl_dated"], "months"] = float("nan")
    return prof.reset_index(drop=True)


def monthly(df: pd.DataFrame, crawl_dated: set[str]) -> pd.DataFrame:
    d = df[~df["outlet"].isin(crawl_dated)]
    month = publication_dates(d).dt.to_period("M")
    t = pd.crosstab(month.astype(str), d["group"]).reindex(columns=list(GROUPS), fill_value=0)
    t = t[t.index != "NaT"]
    return t.reset_index(names="month")


def run(ctx: Context) -> dict:
    crawl_dated = set(ctx.registry.flagged("crawl_dated")) if "crawl_dated" in ctx.registry.table else set()
    out = {}
    parts = []
    if ctx.data.has(S.ARTICLES):
        a = ctx.data.articles()
        parts.append(group_profile(a).assign(data="corpus"))
        ctx.store.write(NAME, "outlets_corpus", outlet_profile(a, crawl_dated))
        if "published_date" in a.columns:
            ctx.store.write(NAME, "monthly", monthly(a, crawl_dated))
        out["corpus_articles"] = len(a)
    primary = ctx.settings.models.primary
    if ctx.data.has(S.ANNOTATED, primary) and ctx.data.has(S.ARTICLES):
        ann = ctx.data.annotated(primary)
        words = a.set_index("article_id")["word_count"]
        ann = ann.assign(word_count=ann["article_id"].map(words))
        parts.append(group_profile(ann).assign(data="annotated"))
        parts.append(group_profile(ann[ann["passages"] > 0]).assign(data="with passages"))
        per = ann.groupby(["group", "outlet"]).agg(
            annotated=("article_id", "size"),
            with_passages=("passages", lambda x: int((x > 0).sum())),
            passages=("passages", "sum"),
            mentions=("mentions", "sum"),
        )
        ctx.store.write(NAME, "outlets_annotated", per.reset_index())
        out["annotated_articles"] = len(ann)
    if not parts:
        return {"skipped": "no articles.csv"}
    ctx.store.write(NAME, "groups", pd.concat(parts, ignore_index=True))
    return out


def missing(ctx: Context) -> str | None:
    return None if ctx.data.has(S.ARTICLES) else "no articles.csv"
