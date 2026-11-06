"""The residual category ALTELE split into the categories the measuring model proposed."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd

from rona_outlets.taxonomy import Taxonomy, read_split
from rona_outlets.text.normalize import target_key

log = logging.getLogger("rona_outlets")

RULES = ("model", "target", "article", "unresolved")
ADDED = ("category_model", "category_rule")


def mapping(split: dict) -> dict[str, str]:
    return {target_key(k): v["category"] for k, v in split["mapping"].items() if v.get("category")}


def check(split: dict, taxonomy: Taxonomy) -> None:
    allowed = set(taxonomy.refined(split).category_ids)
    unknown = sorted({c for c in mapping(split).values()} - allowed)
    if unknown:
        raise ValueError(f"other_split: the mapping uses unknown categories {unknown}")


def _most_frequent(keys: pd.Series, cats: pd.Series) -> dict[str, str]:
    d = pd.DataFrame({"key": keys.to_numpy(), "cat": cats.to_numpy()})
    d = d[d["key"] != ""]
    if not len(d):
        return {}
    n = d.groupby(["key", "cat"]).size().rename("n").reset_index()
    n = n.sort_values(["key", "n", "cat"], ascending=[True, False, True]).drop_duplicates("key")
    return dict(zip(n["key"], n["cat"]))


def assign(other: pd.DataFrame, split: dict) -> pd.DataFrame:
    by_model = other["new_category"].fillna("").astype(str).map(target_key).map(mapping(split))
    cat = by_model.copy()
    rule = pd.Series("model", index=other.index).where(by_model.notna(), "")
    done = by_model.notna()
    keys = other["target"].fillna("").astype(str).map(target_key)
    by_target = keys[~done].map(_most_frequent(keys[done], by_model[done]))
    cat = cat.fillna(by_target)
    rule = rule.mask(rule.eq("") & cat.notna(), "target")
    articles = other["article_id"].astype(str)
    by_article = articles[cat.isna()].map(_most_frequent(articles[done], by_model[done]))
    cat = cat.fillna(by_article)
    rule = rule.mask(rule.eq("") & cat.notna(), "article")
    rule = rule.mask(rule.eq(""), "unresolved")
    return pd.DataFrame({"category": cat.fillna(split["source_category"]), "category_rule": rule})


def refine(mentions: pd.DataFrame, split: dict) -> pd.DataFrame:
    m = mentions.copy()
    original = (m["category_model"] if "category_model" in m.columns else m["category"]).astype(str)
    m["category_model"] = original
    m["category"] = original
    m["category_rule"] = ""
    other = original.eq(split["source_category"])
    if other.any():
        a = assign(m.loc[other], split)
        m.loc[other, "category"] = a["category"]
        m.loc[other, "category_rule"] = a["category_rule"]
    cols = [c for c in mentions.columns if c not in ADDED]
    at = cols.index("category") + 1
    return m[cols[:at] + list(ADDED) + cols[at:]]


TALLY = ["group", "category", "category_model", "category_rule"]


def _table(n: pd.DataFrame, row: str) -> pd.DataFrame:
    t = n.pivot_table(index=row, columns="group", values="n", aggfunc="sum", fill_value=0)
    t["all"] = t.sum(axis=1)
    t.loc["all"] = t.sum(axis=0)
    return t.astype(int)


def summary(counts: pd.DataFrame, source_category: str) -> dict[str, pd.DataFrame]:
    cats = _table(counts, "category")
    rules = _table(counts[counts["category_model"] == source_category], "category_rule")
    rules = rules.reindex([r for r in RULES if r in rules.index] + ["all"])
    return {
        "category_counts": cats,
        "category_shares": cats / cats.loc["all"],
        "rules": rules,
        "rule_shares": rules / rules.loc["all"],
    }


def tally(m: pd.DataFrame) -> pd.DataFrame:
    return m.groupby(TALLY).size().rename("n").reset_index()


def refine_file(path: str | Path, split: dict, chunksize: int = 500_000) -> dict[str, pd.DataFrame]:
    path = Path(path)
    src = split["source_category"]
    head = pd.read_csv(path, nrows=0).columns.tolist()
    label = "category_model" if "category_model" in head else "category"
    parts, offset = [], 0
    for chunk in pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        chunksize=chunksize,
        usecols=[label, "article_id", "target", "new_category"],
    ):
        chunk.index = range(offset, offset + len(chunk))
        offset += len(chunk)
        parts.append(chunk[chunk[label] == src])
    other = pd.concat(parts) if parts else pd.DataFrame(columns=[label, "article_id", "target", "new_category"])
    a = assign(other, split) if len(other) else pd.DataFrame(columns=["category", "category_rule"])
    tmp = path.with_name(path.name + ".tmp")
    cols = [c for c in head if c not in ADDED]
    at = cols.index("category") + 1
    order = cols[:at] + list(ADDED) + cols[at:]
    tallies: list[pd.DataFrame] = []
    try:
        offset = 0
        for i, chunk in enumerate(pd.read_csv(path, dtype=str, keep_default_na=False, chunksize=chunksize)):
            chunk.index = range(offset, offset + len(chunk))
            offset += len(chunk)
            original = chunk[label]
            chunk["category_model"] = original
            chunk["category"] = original
            chunk["category_rule"] = ""
            mine = a.index[(a.index >= chunk.index[0]) & (a.index <= chunk.index[-1])]
            chunk.loc[mine, "category"] = a.loc[mine, "category"]
            chunk.loc[mine, "category_rule"] = a.loc[mine, "category_rule"]
            chunk[order].to_csv(tmp, mode="w" if i == 0 else "a", header=i == 0, index=False, encoding="utf-8")
            tallies.append(tally(chunk))
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, path)
    counts = pd.concat(tallies).groupby(TALLY, as_index=False)["n"].sum()
    return summary(counts, src)


def run(settings, taxonomy: Taxonomy | None = None, data_dir: str | Path | None = None) -> dict[str, pd.DataFrame]:
    split_path = settings.paths.other_split
    split = read_split(settings.path("other_split") if str(split_path) not in ("", ".") else None)
    if not split:
        log.info("no [paths] other_split file: the mentions keep the model's categories")
        return {}
    taxonomy = taxonomy or Taxonomy.load(settings.path("macro_categories"), settings.path("taxonomy"))
    check(split, taxonomy)
    path = Path(data_dir or settings.path("data")) / f"mentions_{settings.annotation.source}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path}: run `rona-outlets annotate tables` first")
    out = refine_file(path, split)
    r = out["rules"]
    log.info("%s: ALTELE mentions by rule\n%s", path.name, r.to_string())
    return out
