#!/usr/bin/env python
"""Build the text-free data release of "More Than Meets the Label" from the private project data.

The private data folder (the one `rona-outlets` reads and writes) holds the article texts, the passages the
measuring models selected and the coders' sheets, none of which may be redistributed. This script copies
everything else the analyses read into a folder with the same layout, so that

    rona-outlets run --data <release>/data

reproduces every analysis that does not tokenize article text (topics, tone, calibration, robustness,
variance partition, primary tests, strata, the checks of the measurement, the hand validation, themes,
the classifier results from saved predictions), and records the URLs of every collected page, so that the
texts can be collected again.

What is removed
---------------
* article texts, titles and authors (articles.csv keeps the columns, empty, so the data contract holds);
  the 16-hex `text_hash` is kept, so a re-collected text can be matched against the one analysed;
* passage texts (passage_texts.csv and every coder sheet that shows a passage);
* verbatim spans the model copied from the text: `opinion` (mentions) and `phrase` (relations);
* raw model answers (annotations/*/jobs.jsonl, parts/, errors.jsonl) and the cleaning report,
  which quotes boilerplate paragraphs.

The coders' labels are released as ONE file in ACAT's consolidated export format (task TASD, both coders,
adjudicated gold, agreemint agreement columns), written by export_validation_acat.py: give --acat with the path of the
ACAT repository. --keep-validation-tables also copies the four validation_*.csv tables that
`rona-outlets run --only validation` reads.

Kept by default, removable with --drop-targets: the target strings of mentions and the head and tail of
relations (names of persons, institutions, parties, places and policies). They are needed by the agreement
between the two models, the target themes and the recall part of the hand validation.

Usage
-----
    python scripts/prepare_release_data.py --src M:/PycharmProjects/rona-outlets/data --out M:/release
    python scripts/prepare_release_data.py --src ... --out ... --with-embeddings --zip
    python scripts/prepare_release_data.py --src ... --out /tmp/smoke --limit 5000   # quick dry run

Only pandas and numpy are needed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

CHUNK = 200_000
MODELS = ("gemma4_31b", "qwen36_27b")

# Columns of each table that may be released. Anything else in the private file is dropped, so a column
# added later to the private tables is never released by accident.
ARTICLE_COLS = ["article_id", "outlet", "group", "word_count", "published_date", "date_source", "fetch_method",
                "text_hash"]
ARTICLE_BLANK = ["title", "text"]  # required by the data contract; released empty
PASSAGE_COLS = ["passage_id", "article_id", "outlet", "group", "selection", "suggested_categories",
                "has_evaluation", "sentence_start", "sentence_end", "word_count", "repaired", "extraction_status"]
MENTION_COLS = ["passage_id", "article_id", "outlet", "group", "selection", "category", "category_model",
                "category_rule", "polarity", "target", "new_category", "entity_type"]
RELATION_COLS = ["passage_id", "article_id", "outlet", "group", "selection", "relation_type", "head", "tail"]
ANNOTATED_COLS = ["article_id", "outlet", "group", "passages", "controls", "mentions", "windows", "truncated"]
RAW_URL_COLS = {"URL": "url", "Domain": "outlet", "Label": "label", "Published Date": "published_date",
                "Word Count": "word_count", "Text Hash": "text_hash"}

# Columns that must never appear non-empty in the release.
FORBIDDEN = {"text", "title", "opinion", "phrase", "passage", "author", "Text", "Title", "Author"}

# Small files copied as they are (relative to the data folder). Missing ones are reported, not fatal.
VALIDATION_TABLES = [  # the inputs of `rona-outlets run --only validation`; with --keep-validation-tables
    "validation_key_private.csv",
    "validation_labels.csv",
    "validation_recall_key_private.csv",
    "validation_recall_labels.csv",
]
COPY_AS_IS = [
    # splitting the residual category
    *[f"refine_{m}_{k}.csv" for m in MODELS for k in ("category_counts", "category_shares", "rule_shares", "rules")],
    # cleaning: counts per outlet and settings, not the report (it quotes boilerplate)
    "cleaning/per_outlet.csv",
    "cleaning/cleaning.json",
    "cleaning/pass1.json",
    "cleaning/verification.json",
    "cleaning/verification.md",
    # the measuring models: settings, scope and verification, not the raw answers
    *[f"annotations/{m}/{f}" for m in MODELS for f in ("run.json", "scope.csv", "verification.json", "verification.md")],
    "annotations/gemma4_31b/entity_types.csv",
    "annotations/gemma4_31b/entity_types.json",
    # topic models and target themes
    *[f"themes/{s}/{f}" for s in ("bertopic", "lda", "nmf") for f in ("assignments.csv", "topics.csv", "quality.json",
                                                                       "distribution.npy")],
    *[f"themes/targets/{f}" for f in ("keys.csv", "themes.csv", "quality.json")],
]
TRANSFORMERS = ("bert-base-romanian-cased-v1", "RoBERT-base", "xlm-roberta-base")
EMBEDDINGS = ("articles.csv", "articles.npy", "targets.csv", "targets.npy", "meta.json")


@dataclass
class Report:
    rows: list = field(default_factory=list)
    problems: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    def add(self, src: Path | None, dst: Path, n_in: int | None, n_out: int | None, dropped: list | None = None):
        self.rows.append({"file": dst, "source": src, "rows_in": n_in, "rows_out": n_out,
                          "dropped_columns": ";".join(dropped or [])})
        if n_in is not None and n_out is not None and n_in != n_out:
            self.problems.append(f"{dst.name}: {n_in} rows read, {n_out} written")

    def problem(self, msg: str):
        self.problems.append(msg)
        print(f"  !! {msg}", flush=True)

    def note(self, msg: str):
        self.notes.append(msg)
        print(f"  .. {msg}", flush=True)


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def header(path: Path) -> list[str]:
    return list(pd.read_csv(path, nrows=0, encoding="utf-8").columns)


def chunks(path: Path, usecols, limit: int | None):
    reader = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8", usecols=usecols,
                         chunksize=CHUNK if not limit else min(CHUNK, limit), nrows=limit)
    yield from reader


def filter_table(src: Path, dst: Path, keep: list[str], rep: Report, limit: int | None, blank: list[str] = (),
                 blank_cols: list[str] = (), rename: dict | None = None, extra=None) -> pd.Index | None:
    """Copy `keep` columns of src to dst chunk by chunk; return the first column's values (ids) for checks."""
    if not src.exists():
        rep.problem(f"missing {src}")
        return None
    cols = header(src)
    use = [c for c in keep if c in cols]
    absent = [c for c in keep if c not in cols]
    if absent:
        rep.note(f"{src.name}: columns not in the source, skipped: {absent}")
    dropped = [c for c in cols if c not in use]
    dst.parent.mkdir(parents=True, exist_ok=True)
    n_in = n_out = 0
    ids = []
    first = True
    for df in chunks(src, use, limit):
        n_in += len(df)
        df = df[use]
        if rename:
            df = df.rename(columns=rename)
        for c in blank:
            df[c] = ""
        for c in blank_cols:
            if c in df.columns:
                df[c] = ""
        if extra is not None:
            df = extra(df)
        ids.append(df.iloc[:, 0])
        df.to_csv(dst, mode="w" if first else "a", header=first, index=False, encoding="utf-8")
        first = False
        n_out += len(df)
    rep.add(src, dst, n_in, n_out, dropped)
    log(f"  {dst.name}: {n_out:,} rows, kept {len(use)} columns, dropped {dropped}")
    return pd.Index(pd.concat(ids, ignore_index=True)) if ids else pd.Index([])


def articles(src: Path, dst: Path, rep: Report, limit, keep_titles: bool) -> pd.Index | None:
    keep = ARTICLE_COLS + (["title"] if keep_titles else [])
    blank = ["text"] if keep_titles else ARTICLE_BLANK

    def order(df):
        return df[["article_id", "outlet", "title", "text", *[c for c in df.columns if c not in
                                                              ("article_id", "outlet", "title", "text")]]]

    return filter_table(src, dst, keep, rep, limit, blank=blank, extra=order)


def long_targets(path: Path, max_words: int, limit) -> tuple[int, int, list[str]]:
    """Count target strings longer than max_words (they may be quoted sentences rather than names)."""
    n = long = 0
    examples = []
    for df in chunks(path, ["target"], limit):
        w = df["target"].str.split().str.len().fillna(0)
        n += len(df)
        hit = df.loc[w > max_words, "target"]
        long += len(hit)
        if len(examples) < 5:
            examples += hit.head(5 - len(examples)).tolist()
    return n, long, examples


def collected_urls(raw_files: list[Path], corpus_ids: set, rep: Report, limit, stratum: str):
    frames = []
    for f in raw_files:
        cols = header(f)
        if "URL" not in cols:
            rep.note(f"{f.name}: no URL column, not a raw article file; skipped")
            continue
        use = [c for c in RAW_URL_COLS if c in cols]
        for df in chunks(f, use, limit):
            frames.append(df.rename(columns=RAW_URL_COLS).assign(raw_file=f.name, stratum=stratum))
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    df["in_corpus"] = df["url"].isin(corpus_ids).astype(int)
    return df


def copy_file(src: Path, dst: Path, rep: Report, rel: str):
    if not src.exists():
        rep.note(f"not found, skipped: {rel}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    rep.add(src, dst, None, None)


def scrub_paths(path: Path):
    """Remove absolute local paths (e.g. M:\\...) from small JSON files."""
    if path.suffix != ".json" or not path.exists() or path.stat().st_size > 5_000_000:
        return
    txt = path.read_text(encoding="utf-8")
    new = re.sub(r'"[A-Za-z]:\\\\[^"]*?\\\\([^"\\]+)"', r'"\1"', txt)
    new = re.sub(r'"/(?:home|Users|mnt|sessions)/[^"]*/([^"/]+)"', r'"\1"', new)
    if new != txt:
        path.write_text(new, encoding="utf-8")


def check_forbidden(root: Path, rep: Report):
    """No released CSV may carry a non-empty text-like column."""
    for f in sorted(root.rglob("*.csv")):
        cols = header(f)
        bad = [c for c in cols if c in FORBIDDEN]
        if not bad:
            continue
        nonempty = False
        for df in pd.read_csv(f, dtype=str, keep_default_na=False, usecols=bad, chunksize=CHUNK):
            if (df != "").any().any():
                nonempty = True
                break
        if nonempty:
            rep.problem(f"{f.relative_to(root)}: text-like column(s) {bad} are not empty")


def check_ids(child: pd.Index | None, parent: pd.Index | None, what: str, rep: Report, limit):
    if child is None or parent is None or limit:
        return
    missing = pd.Index(child.unique()).difference(pd.Index(parent.unique()))
    if len(missing):
        rep.problem(f"{what}: {len(missing):,} ids not found in the parent table (e.g. {list(missing[:3])})")
    else:
        rep.note(f"{what}: all ids found")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def count_rows(path: Path) -> int | None:
    if path.suffix != ".csv":
        return None
    return sum(len(c) for c in pd.read_csv(path, dtype=str, keep_default_na=False, usecols=[0], chunksize=CHUNK))


def build_stratum(src: Path, out: Path, rep: Report, args, label: str, raw_dir: Path | None = None) -> None:
    """One data folder (the main corpus or the extra stratum) -> its text-free copy."""
    log(f"== {label}: {src}")
    art_ids = articles(src / "articles.csv", out / "articles.csv", rep, args.limit, args.keep_titles)
    pas_ids = filter_table(src / "passages.csv", out / "passages.csv", PASSAGE_COLS, rep, args.limit)
    blank_targets = ["target"] if args.drop_targets else []
    blank_rel = ["head", "tail"] if args.drop_targets else []
    passage_index = None
    if pas_ids is not None and not args.limit:
        passage_index = pas_ids
    for m in MODELS:
        if not (src / f"annotated_{m}.csv").exists():
            continue
        ann = filter_table(src / f"annotated_{m}.csv", out / f"annotated_{m}.csv", ANNOTATED_COLS, rep, args.limit)
        check_ids(ann, art_ids, f"{label} annotated_{m}.article_id -> articles", rep, args.limit)
        men = filter_table(src / f"mentions_{m}.csv", out / f"mentions_{m}.csv", MENTION_COLS, rep, args.limit,
                           blank_cols=blank_targets)
        check_ids(men, passage_index, f"{label} mentions_{m}.passage_id -> passages", rep, args.limit)
        if (src / f"relations_{m}.csv").exists() and not args.no_relations:
            filter_table(src / f"relations_{m}.csv", out / f"relations_{m}.csv", RELATION_COLS, rep, args.limit,
                         blank_cols=blank_rel)
        if not args.drop_targets and (out / f"mentions_{m}.csv").exists():
            n, long, ex = long_targets(out / f"mentions_{m}.csv", args.max_target_words, None)
            rep.note(f"{label} mentions_{m}: {long:,} of {n:,} targets longer than {args.max_target_words} words "
                     f"({100 * long / max(n, 1):.3f}%), e.g. {ex[:2]}")
    # URLs of every collected page, with whether it reached the corpus
    raw_dir = raw_dir or src / "raw"
    raw_files = sorted(p for p in raw_dir.glob("*.csv")) if raw_dir.exists() else []
    if raw_files and art_ids is not None:
        log(f"  reading URLs from {[p.name for p in raw_files]}")
        urls = collected_urls(raw_files, set(art_ids), rep, args.limit, label)
        if urls is not None:
            dst = args.out / "urls" / f"collected_pages_{label}.csv"
            dst.parent.mkdir(parents=True, exist_ok=True)
            urls.to_csv(dst, index=False, encoding="utf-8")
            rep.add(None, dst, None, len(urls))
            log(f"  {dst.name}: {len(urls):,} collected pages, {int(urls['in_corpus'].sum()):,} in the corpus")
            if not args.limit:
                not_in_raw = len(set(art_ids) - set(urls["url"]))
                if not_in_raw:
                    rep.note(f"{label}: {not_in_raw:,} corpus articles whose id is not a raw URL "
                             f"(ids normalized during cleaning?)")


def write_readme(args, rep: Report, manifest: pd.DataFrame):
    total = manifest["bytes"].sum() / 1e9
    lines = [
        "# More Than Meets the Label: text-free replication data",
        "",
        "Derived data for Mocanu, Truică and Apostol, *More Than Meets the Label: An Outlet-Level Framework for",
        "Estimands, Inference and Evaluation in Source-Labeled News*.",
        "Code: https://github.com/DS4AI-UPB/more-than-meets-the-label (analyses) and",
        "https://github.com/DS4AI-UPB/outletwise (the statistics package).",
        "",
        f"Built {time.strftime('%Y-%m-%d')} by `scripts/prepare_release_data.py`"
        f"{' (targets removed)' if args.drop_targets else ''}. {len(manifest)} files, {total:.2f} GB.",
        "",
        "## What is not here",
        "",
        "The article texts, titles and authors, the passages the language model selected, the verbatim",
        "evaluative spans it copied (`opinion`, `phrase`) and its raw answers. The texts are protected by",
        "copyright and were collected under the text-and-data-mining exception for research organizations",
        "(Directive (EU) 2019/790, Art. 3; Romanian Law No. 69/2022), which does not allow redistribution.",
        "`articles.csv` keeps empty `title` and `text` columns so that the code's data contract holds.",
        "",
        "## Layout",
        "",
        "| Path | Contents |",
        "|---|---|",
        "| `data/articles.csv` | one row per article of the corpus: `article_id` (its URL), outlet, group, word count, "
        "publication date and its source, `text_hash` (first 16 hex digits of the hash of the cleaned text) |",
        "| `data/passages.csv` | every passage the model selected (`selection = llm`) or that was drawn at random as a "
        "control (`random`): its article, sentence span, word count and suggested categories, no text |",
        "| `data/mentions_<model>.csv` | every target mention: category (as given by the model and after splitting the "
        "residual category), polarity, entity type" + ("" if args.drop_targets else ", target string") + " |",
        "| `data/relations_<model>.csv` | source-target relations and their type, without the copied phrase |",
        "| `data/annotated_<model>.csv` | every article the model read, with its number of passages and mentions |",
        "| `data/validation_acat_consolidated.csv` | the hand validation in ACAT's consolidated export format (task "
        "TASD): one row per item, `coder_A_TASD` and `coder_B_TASD` (target, category, polarity), the adjudicated "
        "label in `Tuple_Annotations` with `Curation_Notes`, the model's triplets in `model_TASD`, and the coders' "
        "agreement on the 281 double-coded items, per category and per polarity, computed with agreemint "
        "(Krippendorff's alpha with its 95% interval, Cohen's kappa, Gwet's AC1, observed agreement); the passage "
        "(`text`) is left empty |",
        "| `data/validation_acat_consolidated.json` | the same in ACAT's consolidated JSON export format |",
        "| `data/themes/` | topic models (assignments of every article, top words) and target themes |",
        "| `data/transformer/` | predictions and training records of the fine-tuned classifiers |",
        "| `data/cleaning/`, `data/annotations/` | cleaning counts per outlet, model settings, scope and verification |",
        "| `data/mass/` | the stratum of mass-audience and later-collected listed outlets, same layout |",
        "| `urls/collected_pages_*.csv` | every collected page, with `in_corpus` = 1 if it survived cleaning |",
        "| `MANIFEST.csv` | every file with its rows, size and SHA-256 |",
        "",
        "`group` uses the code's names: `reliable` = established newsrooms, `unreliable` = listed outlets",
        "(sites on the 2017 *De necrezut* list). These are the names of the code, not judgments of the outlets.",
        "",
        "## Reproducing the results",
        "",
        "```bash",
        "git clone https://github.com/DS4AI-UPB/more-than-meets-the-label && cd more-than-meets-the-label",
        "python -m pip install -r requirements-dev.txt && python -m pip install -e . --no-deps",
        "# unpack this archive so that its data/ replaces the repository's empty data/",
        "rona-outlets check-data",
        "rona-outlets run --only composition topics tone calibration nulls robustness strata primary \\",
        "    models agreement selection macro_validation themes"
        + (" validation" if args.keep_validation_tables else ""),
        "```",
        "",
        "These analyses read only the tables above. The analyses that tokenize article text (`style`,",
        "`vocabulary`, `classification`, `unsupervised`, the transfer part of `strata`, `embed`, `finetune`) need",
        "the texts: re-collect them from the URLs in `data/articles.csv` (pages change or disappear, so compare",
        "with `text_hash`) and rebuild `articles.csv` with `rona-outlets clean`. Their published outputs are in",
        "the repository's `results/` folder.",
        "",
        "## Personal data",
        "",
        "Target strings name persons, mostly public figures, as the model extracted them from news articles."
        if not args.drop_targets else "Target strings were removed.",
        "The paper analyzes them only in aggregate, at the level of outlets. Do not use them to profile individuals.",
        "",
        "## License",
        "",
        "Derived data: CC BY 4.0. The articles remain under the copyright of their publishers.",
    ]
    if rep.notes:
        lines += ["", "## Build notes", ""] + [f"* {n}" for n in rep.notes]
    (args.out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--src", type=Path, required=True, help="the private data folder (rona-outlets/data)")
    p.add_argument("--out", type=Path, required=True, help="release folder to create (must be new or empty)")
    p.add_argument("--drop-targets", action="store_true",
                   help="blank target strings (mentions) and head/tail (relations); breaks agreement, target themes "
                        "and the recall part of the hand validation")
    p.add_argument("--keep-titles", action="store_true", help="keep article titles (off by default)")
    p.add_argument("--no-relations", action="store_true", help="leave out relations_*.csv (no analysis reads them)")
    p.add_argument("--no-mass", action="store_true", help="leave out the extra stratum (data/mass)")
    p.add_argument("--with-embeddings", action="store_true",
                   help="also copy BGE-M3 embeddings (~2.6 GB) and the classifiers' representations (*.npz)")
    p.add_argument("--max-target-words", type=int, default=12, help="report targets longer than this")
    p.add_argument("--limit", type=int, default=None, help="read only the first N rows of each table (dry run)")
    p.add_argument("--acat", type=Path, default=None,
                   help="ACAT repository: write the coders' labels as one ACAT consolidated CSV")
    p.add_argument("--agreemint", type=Path, default=None,
                   help="agreemint repository, if the package is not installed (coders' agreement)")
    p.add_argument("--keep-validation-tables", action="store_true",
                   help="also copy the validation_*.csv tables the validation analysis reads")
    p.add_argument("--zip", action="store_true", help="also write <out>.zip")
    p.add_argument("--raw", type=Path, default=None,
                   help="raw scraper files of the main stratum, for the URL list (default: <src>/raw)")
    p.add_argument("--expected-articles", type=int, default=335_478,
                   help="rows articles.csv must have (the paper's corpus size)")
    args = p.parse_args(argv)

    src, out = args.src.resolve(), args.out.resolve()
    args.out = out
    if not (src / "articles.csv").exists():
        p.error(f"{src} has no articles.csv: point --src at the private data folder")
    if out.exists() and any(out.iterdir()):
        p.error(f"{out} is not empty")
    if src == out or src in out.parents:
        p.error("--out must be outside --src")
    data = out / "data"
    data.mkdir(parents=True)
    rep = Report()
    t0 = time.time()

    build_stratum(src, data, rep, args, "main", args.raw)
    if not args.no_mass and (src / "mass" / "articles.csv").exists():
        build_stratum(src / "mass", data / "mass", rep, args, "mass")
        for rel in ("cleaning/per_outlet.csv", "cleaning/cleaning.json", "cleaning/verification.json",
                    "cleaning/verification.md", "annotations/gemma4_31b/run.json",
                    "annotations/gemma4_31b/scope.csv", "annotations/gemma4_31b/verification.json",
                    "annotations/gemma4_31b/verification.md", "refine_gemma4_31b_category_counts.csv",
                    "refine_gemma4_31b_category_shares.csv", "refine_gemma4_31b_rules.csv"):
            copy_file(src / "mass" / rel, data / "mass" / rel, rep, f"mass/{rel}")

    log("== coders' labels")
    if args.acat:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import export_validation_acat
        dst = data / "validation_acat_consolidated.csv"
        argv = ["--src", str(src), "--acat", str(args.acat), "--out", str(dst)]
        if args.agreemint:
            argv += ["--agreemint", str(args.agreemint)]
        if export_validation_acat.main(argv) != 0:
            rep.problem("export_validation_acat.py failed")
        rep.add(None, dst, None, None)
        rep.add(None, dst.with_suffix(".json"), None, None)
    elif not args.keep_validation_tables:
        rep.problem("no coders' labels in the release: give --acat (ACAT format) or --keep-validation-tables")
    if args.keep_validation_tables:
        for rel in VALIDATION_TABLES:
            copy_file(src / rel, data / rel, rep, rel)

    log("== small files")
    for rel in COPY_AS_IS:
        copy_file(src / rel, data / rel, rep, rel)
    for name in TRANSFORMERS:
        d = src / "transformer" / name
        for f in ("predictions.csv", "meta.json", "training.json"):
            copy_file(d / f, data / "transformer" / name / f, rep, f"transformer/{name}/{f}")
        for f in sorted((d / "parts").glob("*")) if (d / "parts").exists() else []:
            if f.suffix in (".csv", ".json") or (args.with_embeddings and f.suffix == ".npz"):
                copy_file(f, data / "transformer" / name / "parts" / f.name, rep, str(f))
    if args.with_embeddings:
        for f in EMBEDDINGS:
            copy_file(src / "embeddings" / "bge_m3" / f, data / "embeddings" / "bge_m3" / f, rep, f"embeddings/{f}")
    for f in data.rglob("*.json"):
        scrub_paths(f)

    log("== checks")
    check_forbidden(out, rep)
    if (data / "validation_key_private.csv").exists() and (data / "mentions_gemma4_31b.csv").exists() \
            and not args.limit:
        key = pd.read_csv(data / "validation_key_private.csv", dtype=str, keep_default_na=False)
        check_ids(pd.Index(key["passage_id"]), pd.read_csv(data / "passages.csv", usecols=["passage_id"],
                                                           dtype=str)["passage_id"].pipe(pd.Index),
                  "validation key passage_id -> passages", rep, args.limit)
    if not args.limit:
        n = count_rows(data / "articles.csv")
        expected = args.expected_articles
        (rep.note if n == expected else rep.problem)(f"articles.csv has {n:,} rows (paper: {expected:,})")

    log("== manifest")
    rows = []
    for f in sorted(x for x in out.rglob("*") if x.is_file()):
        rows.append({"path": f.relative_to(out).as_posix(), "bytes": f.stat().st_size,
                     "rows": count_rows(f), "sha256": sha256(f)})
    manifest = pd.DataFrame(rows)
    write_readme(args, rep, manifest)
    rows.append({"path": "README.md", "bytes": (out / "README.md").stat().st_size, "rows": None,
                 "sha256": sha256(out / "README.md")})
    pd.DataFrame(rows).to_csv(out / "MANIFEST.csv", index=False)
    (out / "build_log.json").write_text(json.dumps({
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "options": {k: str(v) for k, v in vars(args).items() if k not in ("src", "out")},
        "problems": rep.problems, "notes": rep.notes,
        "dropped_columns": {Path(r["file"]).relative_to(out).as_posix(): r["dropped_columns"]
                            for r in rep.rows if r["dropped_columns"]},
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.zip:
        log("== zip")
        shutil.make_archive(str(out), "zip", root_dir=out.parent, base_dir=out.name)

    log(f"done in {(time.time() - t0) / 60:.1f} min: {len(rows)} files, "
        f"{manifest['bytes'].sum() / 1e9:.2f} GB in {out}")
    if rep.problems:
        print("\nPROBLEMS (fix before uploading):", *rep.problems, sep="\n  - ")
        return 1
    print("No problems found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
