"""Verification of the raw files and of the cleaned corpus (``rona-outlets verify``)."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from rona_outlets.checks import Report
from rona_outlets.config import Settings
from rona_outlets.corpus import raw as R
from rona_outlets.corpus.textrules import text_hash
from rona_outlets.data import schema as S
from rona_outlets.data.loaders import DataError, InputData
from rona_outlets.outlets import OutletRegistry
from rona_outlets.utils.hashing import file_digest
from rona_outlets.utils.io import iter_csv, read_json


def raw_profile(files: list[Path], period: tuple[str, str]) -> pd.DataFrame:
    """One row per outlet (lower-case domain) of the raw files."""
    c: dict[str, Counter] = defaultdict(Counter)
    labels: dict[str, set] = defaultdict(set)
    seen: set[str] = set()
    for path in files:
        for row in iter_csv(path):
            o = row.get("Domain", "").strip().lower()
            c[o]["rows"] += 1
            labels[o].add(row.get("Label", "").strip().lower())
            if row["URL"] in seen:
                c[o]["repeated_url"] += 1
            seen.add(row["URL"])
            text = row.get("Text") or ""
            if not text.strip():
                c[o]["no_text"] += 1
                continue
            d = (row.get("Published Date") or "").strip()[:10]
            if not d:
                c[o]["undated"] += 1
            elif not (period[0] <= d <= period[1]):
                c[o]["outside_period"] += 1
            if row.get("Text Hash") and row["Text Hash"] != text_hash(text):
                c[o]["hash_mismatch"] += 1
            if row.get("Word Count") and row["Word Count"] != str(len(text.split())):
                c[o]["word_count_mismatch"] += 1
    rows = []
    for o, cnt in c.items():
        rows.append({"outlet": o, "labels": ";".join(sorted(labels[o])), **cnt})
    cols = ["rows", "repeated_url", "no_text", "undated", "outside_period", "hash_mismatch", "word_count_mismatch"]
    df = pd.DataFrame(rows)
    for col in cols:
        if col not in df.columns:
            df[col] = 0
    df[cols] = df[cols].fillna(0).astype(int)
    return df[["outlet", "labels", *cols]].sort_values("rows", ascending=False).reset_index(drop=True)


def verify_raw(settings: Settings, rep: Report, registry: OutletRegistry) -> list[Path]:
    v = settings.verification
    scanned = R.scan(settings.path("raw"))
    if not scanned:
        rep.error("raw files", f"no CSV in {settings.path('raw')}: put the scraper's articles file there")
        return []
    rep.info("raw files", "read and ignored files", pd.DataFrame([f.describe() for f in scanned]))
    files = [f.path for f in scanned if f.used]
    if not files:
        rep.error("raw files", f"no article file in {settings.path('raw')} (needs columns {', '.join(R.REQUIRED)})")
        return []
    for f in files:
        if "reject" in f.name.lower():
            rep.warning("raw files", f"{f.name} looks like a rejection file but has article columns; it is read")
        header = set(pd.read_csv(f, nrows=0).columns)
        missing = [c for c in R.RAW_FIELDS if c not in header]
        if missing:
            rep.warning("raw columns", f"{f.name} lacks optional column(s) {missing}")
    prof = raw_profile(files, (v.period_start, v.period_end))
    rep.summary["raw_rows"] = int(prof["rows"].sum())
    groups = registry.groups()
    crawl_dated = set(registry.flagged("crawl_dated")) if "crawl_dated" in registry.table else set()

    multi = prof[prof["labels"].str.contains(";")]
    if len(multi):
        rep.error("labels", "outlets with more than one label in the raw files", multi[["outlet", "labels", "rows"]])
    prof["label_group"] = prof["labels"].map(lambda s: R.group_of_label(s.split(";")[0]))
    prof["registry_group"] = prof["outlet"].map(groups)
    known = prof[prof["registry_group"].notna()]
    bad = known[known["label_group"] != known["registry_group"]]
    if len(bad):
        rep.error(
            "labels",
            "the scraper's label disagrees with the registry (config/outlets.csv): fix one of them",
            bad[["outlet", "labels", "registry_group", "rows"]],
        )
    unknown = prof[prof["registry_group"].isna()]
    if len(unknown):
        rep.warning(
            "registry",
            "outlets in the raw files but not in the registry are left out of the corpus; add them to "
            "config/outlets.csv to include them",
            unknown[["outlet", "labels", "rows"]],
        )
    absent = sorted(set(groups) - set(prof["outlet"]))
    if absent:
        rep.warning("registry", f"registry outlets with no raw article: {absent}")

    dated = prof.assign(
        texts=prof["rows"] - prof["no_text"],
        undated_share=lambda d: d["undated"] / (d["rows"] - d["no_text"]).clip(lower=1),
        outside_share=lambda d: d["outside_period"] / (d["rows"] - d["no_text"] - d["undated"]).clip(lower=1),
        crawl_dated=lambda d: d["outlet"].isin(crawl_dated),
    )
    cols = ["outlet", "texts", "undated", "undated_share", "outside_period", "outside_share", "crawl_dated"]
    und = dated[(dated["undated_share"] > v.max_undated) & ~dated["crawl_dated"]]
    if len(und):
        rep.warning(
            "dates",
            f"more than {v.max_undated:.0%} undated articles (not flagged crawl_dated in the registry)",
            und[cols],
        )
    out = dated[dated["outside_share"] > v.max_outside_period]
    if len(out):
        rep.warning("dates", f"dated articles outside {v.period_start} .. {v.period_end}", out[cols])
    damaged = prof[(prof["hash_mismatch"] > 0) | (prof["word_count_mismatch"] > 0)]
    if len(damaged):
        rep.warning(
            "integrity",
            "rows whose text no longer matches the scraper's text hash or word count (edited or damaged file?)",
            damaged[["outlet", "rows", "hash_mismatch", "word_count_mismatch"]],
        )
    rep.info("raw outlets", "raw rows per outlet", prof.drop(columns=["label_group"]))
    return files


def verify_corpus(settings: Settings, rep: Report, registry: OutletRegistry, files: list[Path]) -> None:
    v, s = settings.verification, settings
    path = S.articles_path(s)
    if not path.exists():
        rep.error("corpus", f"{path} not found: run `rona-outlets clean`")
        return
    data = InputData(s.path("data"), registry)
    try:
        a = data.articles()
    except (DataError, ValueError) as exc:
        rep.error("corpus", f"{path.name}: {exc}")
        return
    rep.summary["corpus_articles"] = len(a)
    meta = read_json(Path(s.path("cleaning")) / "cleaning.json")
    if not meta:
        rep.warning("provenance", "no cleaning.json: the corpus was not made by `rona-outlets clean` here")
    else:
        made = {f["file"]: f.get("sha256") for f in meta.get("raw_files", []) if f.get("used")}
        now = {f.name: file_digest(f) for f in files}
        if made != now:
            rep.error(
                "provenance",
                "the corpus was cleaned from other raw files than those in data/raw now: run `rona-outlets clean`",
            )
        else:
            rep.info("provenance", "the corpus was cleaned from the raw files in data/raw (SHA-256 checked)")
        if meta.get("settings") != {
            "min_words": s.cleaning.min_words,
            "min_share": s.cleaning.min_share,
            "min_docs": s.cleaning.min_docs,
            "keep_duplicates": s.cleaning.keep_duplicates,
        }:
            rep.error("provenance", "the corpus was cleaned with other [cleaning] settings: run `rona-outlets clean`")
    dup_id = int(a["article_id"].duplicated().sum())
    if dup_id:
        rep.error("corpus", f"{dup_id} repeated article ids")
    if "text_hash" in a.columns and not s.cleaning.keep_duplicates:
        dup_text = int(a["text_hash"].duplicated().sum())
        if dup_text:
            rep.error("corpus", f"{dup_text} repeated texts")
    short = int((a["word_count"] < s.cleaning.min_words).sum())
    if short:
        rep.error("corpus", f"{short} articles under {s.cleaning.min_words} words")
    missing = sorted(set(registry.groups()) - set(a["outlet"]))
    if missing:
        rep.warning("corpus", f"registry outlets without articles in the corpus: {missing}")
    per = Path(s.path("cleaning")) / "per_outlet.csv"
    if per.exists():
        po = pd.read_csv(per)
        po["dropped_share"] = 1 - po["kept"] / po["input"].clip(lower=1)
        lossy = po[(po["dropped_share"] > v.max_cleaning_loss) & po["outlet"].isin(registry.groups())]
        if len(lossy):
            rep.warning(
                "cleaning",
                f"outlets that lost more than {v.max_cleaning_loss:.0%} of their articles in cleaning "
                "(data/cleaning/report.txt shows why)",
                lossy,
            )
    summary = (
        a.groupby("group")
        .agg(outlets=("outlet", "nunique"), articles=("article_id", "size"), words=("word_count", "sum"))
        .reset_index()
    )
    rep.info("corpus", "the cleaned corpus", summary)


def run(settings: Settings) -> Report:
    rep = Report("Verification of the raw files and the cleaned corpus")
    registry = OutletRegistry.of(settings)
    files = verify_raw(settings, rep, registry)
    verify_corpus(settings, rep, registry, files)
    rep.write(settings.path("cleaning"))
    return rep
