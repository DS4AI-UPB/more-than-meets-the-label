#!/usr/bin/env python
"""Export the hand validation of the measuring model as one ACAT consolidated CSV (task TASD).

ACAT (https://github.com/.../manual-absa-aspect-annotation) exports a dataset annotated by several people as
`<name>_consolidated.csv`: the dataset's own columns, the master row's annotations (`Tuple_Annotations`, the
curated gold, with `Curation_Notes`), then for every annotator `<user>_ACSA`, `_Clause`, `_ATSA`, `_ASTE`,
`_<TASK>` and `_Time`, then dataset-level agreement columns. This script writes the coders' labels in exactly
that layout, using ACAT's own code to build the tuples (TupleService.normalize, which also anchors each target
in the passage), so the file can be imported into ACAT again.

The agreement columns are computed with agreemint, as in the paper, separately for the category and the
polarity on the 281 double-coded items (Krippendorff's alpha with its 95% bootstrap interval, Cohen's kappa,
Gwet's AC1, observed agreement). They repeat on every row, as in ACAT's export. ACAT's own TASD agreement is
not used: it scores (target, category) as one unit, so a category disagreement counts as a missed tuple.

The task is TASD (target, category, polarity), one row per item:

* subsample = mention_validation (v0001-v0930): one target the model (Gemma 4 31B) proposed, labelled by
  coder A (all 930) and coder B (281 double-coded); Tuple_Annotations holds the adjudicated label where the
  coders disagreed (65 items, Curation_Notes says whose reading was adopted) and coder A's label elsewhere,
  the label the analyses use. A coder who judged the span not to be a target left an empty list ("[]").
  Targets are anchored in the passage by ACAT's own matcher (exact, then case-insensitive), then with
  cedilla/comma-below and non-breaking spaces folded; a target that is still not found stops the export.
* subsample = recall (r0001-r0289): randomly drawn passages in which coder A marked every target without
  seeing the model's output; coder B did not code these.

`model_TASD` holds the model's own triplets in the same format. Categories are lower-cased, as ACAT stores
labels (e.g. RUSIA_UCRAINA -> rusia_ucraina). The coders' working time was not recorded (`*_Time` is empty).

The `text` column (the passage) is left EMPTY by default: the passages are copyrighted news text. The target
offsets still refer to the passage, which can be rebuilt from `article_id` (its URL) and `passage_id`.
--with-text writes the passages too, for a private copy that can be re-imported into ACAT.

Usage
-----
    python scripts/export_validation_acat.py --src M:/PycharmProjects/rona-outlets/data \
        --acat M:/PycharmProjects/manual-absa-aspect-annotation --agreemint "M:/PhD/DS4A git/agreemint" \
        --out validation_acat_consolidated.csv

--agreemint is only needed when agreemint is not installed (pip install agreemint).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

TASK = "tasd"
USERS = {"A": "coder_A", "B": "coder_B"}
CLASSIC = ("ACSA", "Clause", "ATSA", "ASTE")
VALIDATION_DIR = "hand validation TODO/standardized"   # per-coder labels with the target of every item

# Boilerplate that cleaning missed: the copyright notice at the end of every agerpres.ro article (the editor credit
# before it changes, so the paragraph never repeats exactly). A passage that is (almost) only this notice is not news.
BOILERPLATE = re.compile(
    r"AGERPRES\s*/?\s*\([^)]*\)|Con[tţț]inutul website-ului www\.agerpres\.ro[^.]*\.|Toate informa[tţț]iile publicate pe acest"
    r" site de c[aă]tre AGERPRES[^.]*\.|Sunt interzise copierea[^.]*\.|Informa[tţț]iile transmise pe www\.agerpres\.ro[^.]*\.(?:\s*"
    r"\d+ de semne\.)?|[^.]*500 de semne\.|Detalii [iî]n sec[tţț]iunea Condi[tţț]ii de utilizare\.|Dac[aă] sunte[tţț]i interesa[tţț]i de"
    r" preluarea [sş]tirilor AGERPRES[^@]*@agerpres\.ro\.?", re.I)
MIN_NEWS_WORDS = 10


def boilerplate_only(text: str) -> bool:
    """True when a passage has fewer than MIN_NEWS_WORDS words once the boilerplate is removed."""
    return bool(text) and BOILERPLATE.search(text) is not None and len(BOILERPLATE.sub(" ", text).split()) < MIN_NEWS_WORDS


# Romanian comma-below vs cedilla: the coders' sheets and the passages do not always use the same one.
_FOLD = str.maketrans({"ş": "ș", "Ş": "Ș", "ţ": "ț", "Ţ": "Ț", "\u00a0": " "})


def load_acat(acat: Path):
    """Import ACAT's TupleService (pure Python: no Flask app or database needed)."""
    sys.path.insert(0, str(acat))
    from services.tuple_service import TupleService  # noqa: E402
    from utils.absa_tasks import get_tuple_task  # noqa: E402
    return TupleService, get_tuple_task(TASK)["short"]


def load_agreemint(path: Path | None):
    if path is not None:
        sys.path.insert(0, str(path / "src" if (path / "src" / "agreemint").exists() else path))
    try:
        import agreemint  # noqa: E402
    except ImportError:
        sys.exit("agreemint not found: pip install agreemint, or give --agreemint with the repository path")
    return agreemint


def read(path: Path) -> pd.DataFrame:
    if not path.exists():
        sys.exit(f"missing {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")


def guard_csv(df: pd.DataFrame) -> pd.DataFrame:
    """ACAT's ExportService.guard_csv: prefix cells that would start a spreadsheet formula with '."""
    num = re.compile(r"^-?\d+(\.\d+)?$")

    def guard(v):
        if isinstance(v, str) and v and v[0] in "=+-@\t\r" and not num.match(v):
            return "'" + v
        return v

    return df.map(guard) if hasattr(df, "map") else df.applymap(guard)


class Builder:
    def __init__(self, ts):
        self.ts = ts
        self.unanchored = []

    def tuple(self, item, target, category, polarity, text):
        """One TASD tuple via ACAT's normalizer; a target not found in the passage keeps offsets -1."""
        if not str(category).strip() or str(category).upper() == "NONE" or not str(polarity).strip():
            return None
        raw = {"aspect_term": target, "category": category, "polarity": polarity}
        t = self.ts.normalize(TASK, raw, text)
        if t is None and text:
            folded = text.translate(_FOLD)
            t = self.ts.normalize(TASK, {**raw, "aspect_term": str(target).translate(_FOLD)}, folded)
            if t is not None:       # put the passage's own spelling back
                t["aspect_term"] = text[t["aspect_start"]:t["aspect_end"]]
        if t is None:
            # Not in the passage even after folding case and diacritics. Offsets -1 would mean an implicit
            # (NULL) target to ACAT, so record it and stop before writing anything.
            self.unanchored.append((item, target))
        return t

    def cell(self, tuples, done=True):
        tuples = [t for t in tuples if t]
        seen, out = set(), []
        for t in tuples:
            k = self.ts.key(TASK, t)
            if k not in seen:
                seen.add(k)
                out.append(t)
        out.sort(key=lambda t: (t["aspect_start"], t["category"]))
        return self.ts.dump(out, empty_done=done) or ""


def model_triplets(s: str):
    """'target | CATEGORY | polarity || ...' -> [(target, category, polarity)]"""
    out = []
    for part in filter(None, (p.strip() for p in s.split("||"))):
        bits = [b.strip() for b in part.rsplit("|", 2)]
        if len(bits) == 3:
            out.append(tuple(bits))
    return out


def build(src: Path, ts, b: Builder, with_text: bool) -> tuple[pd.DataFrame, dict]:
    vdir = src / VALIDATION_DIR
    key = read(src / "validation_key_private.csv")
    labels = read(vdir / "mentions_labels.csv")
    adjudicated = read(src / "validation_labels.csv")
    adjudicated = adjudicated[adjudicated["coder"] == "adjudicated"].set_index("item_id")
    sheet = read(src / "validation_sheet_blind_A.csv").set_index("item_id")["passage"]
    rkey = read(src / "validation_recall_key_private.csv")
    rlab = read(src / "validation_recall_labels.csv")
    rsheet = read(src / "validation_recall_sheet.csv").set_index("item_id")["passage"]

    rows, per_user = [], {u: {} for u in USERS.values()}

    # mention validation: one model target per item
    by_item = {i: g.set_index("coder") for i, g in labels.groupby("item_id")}
    for _, k in key.iterrows():
        i, text = k["item_id"], sheet.get(k["item_id"], "")
        g = by_item[i]
        target = g["target"].iloc[0]
        row = {"text": text, "item_id": i, "subsample": "mention_validation", "passage_id": k["passage_id"],
               "article_id": k["article_id"], "outlet": k["outlet"], "group": k["group"],
               "double_coded": int(len(g) > 1), "macro_category": k["unit"],
               "model_category_before_split": k["category_original"], "sampling_weight": k["weight"],
               "model_TASD": b.cell([b.tuple(i, target, k["category_model"], k["polarity_model"], text)])}
        for c, user in USERS.items():
            if c in g.index:
                r = g.loc[c]
                row[f"{user}_TASD"] = b.cell([b.tuple(i, target, r["category_human"], r["polarity_human"], text)])
                row[f"{user}_comment"] = r["comment"]
                per_user[user][i] = row[f"{user}_TASD"]
        if i in adjudicated.index:
            a = adjudicated.loc[i]
            row["Tuple_Annotations"] = b.cell([b.tuple(i, target, a["category_human"], a["polarity_human"], text)])
            row["Curation_Notes"] = ts.dump_notes({"note": a["comment"], "curated_by": "adjudicator"})
        else:
            row["Tuple_Annotations"] = row[f"{USERS['A']}_TASD"]
        rows.append(row)

    # recall: coder A lists every target of a random passage
    rl = {i: g for i, g in rlab.groupby("item_id")}
    for _, k in rkey.iterrows():
        i, text = k["item_id"], rsheet.get(k["item_id"], "")
        g = rl.get(i, pd.DataFrame(columns=rlab.columns))
        a = b.cell([b.tuple(i, r["target"], r["category_human"], r["polarity_human"], text)
                    for _, r in g.iterrows() if r["target"].strip()])
        rows.append({"text": text, "item_id": i, "subsample": "recall", "passage_id": k["passage_id"],
                     "article_id": k["article_id"], "outlet": k["outlet"], "group": k["group"],
                     "double_coded": 0, "sampling_weight": k["weight"],
                     "model_TASD": b.cell([b.tuple(i, *t, text) for t in model_triplets(k["model_targets"])]),
                     f"{USERS['A']}_TASD": a, f"{USERS['A']}_comment": "; ".join(c for c in g["comment"] if c),
                     "Tuple_Annotations": a})
        per_user[USERS["A"]][i] = a

    df = pd.DataFrame(rows).fillna("")
    df["boilerplate_only"] = df["text"].map(boilerplate_only).astype(int)
    if not with_text:
        df["text"] = ""
    return df, per_user


def agreement(am, labels_csv: Path) -> dict:
    """Coder A vs coder B on the double-coded items, per dimension, with agreemint (as in the paper)."""
    import csv

    with labels_csv.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for name, column in (("Category", "category_human"), ("Polarity", "polarity_human")):
        scheme = am.labels(categories=sorted({r[column] for r in rows}), headline="krippendorff_alpha")
        ag = am.Agreement.read(labels_csv, scheme, item="item_id", annotator="coder", fields={"label": column},
                               where=lambda r: str(r.get("double_coded")) == "1")
        lo, hi = ag.alpha_interval().krippendorff_alpha_ci
        out.update({f"{name}_Krippendorff_Alpha": round(ag.alpha(), 4),
                    f"{name}_Alpha_CI_low": round(lo, 4), f"{name}_Alpha_CI_high": round(hi, 4),
                    f"{name}_Cohen_Kappa": round(ag.cohen(), 4), f"{name}_Gwet_AC1": round(ag.gwet_ac1(), 4),
                    f"{name}_Agreement": round(ag.observed(), 4)})
    out["Agreement_Items"] = len({r["item_id"] for r in rows if str(r.get("double_coded")) == "1"})
    out["Agreement_Computed_With"] = f"agreemint {am.__version__}"
    return out


def to_json(df: pd.DataFrame, meta: list[str], scores: dict, name: str, short: str) -> dict:
    """ACAT's consolidated JSON export (ExportService.handle_json_shared) for the same rows.

    Two departures, both to keep information ACAT's cleaner would drop: a coder who finished an item with
    nothing to annotate keeps "tasd": [] (ACAT drops the empty list, so it would look uncoded), and the
    model's triplets are kept as a list under metadata["model_TASD"].
    """
    key = TASK
    records = []
    for idx, r in df.reset_index(drop=True).iterrows():
        metadata = {}
        for c in meta:
            v = r.get(c, "")
            if c == "model_TASD":
                v = json.loads(v) if v else []
            if v not in ("", None):
                metadata[c] = v
        original = {}
        if r["Tuple_Annotations"]:
            original[key] = json.loads(r["Tuple_Annotations"])
        if r["Curation_Notes"]:
            original["curation"] = json.loads(r["Curation_Notes"])
        users = {}
        for user in USERS.values():
            cell = r.get(f"{user}_{short}", "")
            if cell:
                users[user] = {key: json.loads(cell)}
        record = {"row_index": idx}
        if r["text"]:
            record["text"] = r["text"]
        record.update({"metadata": metadata, "original_annotations": original, "annotations_by_user": users})
        records.append(record)
    return {"dataset_info": {"name": name, "task": short, "total_records": len(records)},
            "inter_annotator_agreement": scores, "agreement_with_owner": {}, "data": records}


def write_per_coder(df: pd.DataFrame, short: str, outdir: Path) -> list[Path]:
    """One ACAT import file per coder (task TASD), with the passage text, which ACAT needs to anchor targets.

    Each file is in ACAT's plain import format: a `text` column, the coder's triplets in a `tasd` column (JSON,
    the format ACAT exports) and the item's metadata. Coder B's file has only the 281 items B coded. The files
    contain copyrighted passages: for a private ACAT instance only, never for the release. Passages that are only
    boilerplate (boilerplate_only = 1 in the consolidated file) are left out.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    meta = ["item_id", "subsample", "passage_id", "article_id", "outlet", "group", "double_coded"]
    df = df[df["boilerplate_only"] == 0]  # not news: the passage is the outlet's copyright notice
    written, labels = [], set()
    for code, user in USERS.items():
        col = f"{user}_{short}"
        part = df[df[col] != ""]
        out = pd.DataFrame({"text": part["text"], **{c: part[c] for c in meta}, "tasd": part[col],
                            "coder_note": part.get(f"{user}_comment", "")})
        for cell in out["tasd"]:
            labels.update(t["category"] for t in json.loads(cell))
        path = outdir / f"validation_acat_import_coder_{code}.csv"
        guard_csv(out).to_csv(path, index=False, encoding="utf-8-sig")
        written.append(path)
    cats = outdir / "validation_acat_categories.txt"
    cats.write_text("\n".join(sorted(labels)) + "\n", encoding="utf-8")
    return [*written, cats]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--src", type=Path, required=True, help="the private data folder (rona-outlets/data)")
    p.add_argument("--acat", type=Path, required=True, help="the ACAT repository (manual-absa-aspect-annotation)")
    p.add_argument("--out", type=Path, required=True, help="the CSV to write")
    p.add_argument("--agreemint", type=Path, default=None,
                   help="agreemint repository, if the package is not installed")
    p.add_argument("--json", type=Path, default=None,
                   help="also write ACAT's consolidated JSON (default: next to --out, same name, .json)")
    p.add_argument("--no-json", action="store_true", help="do not write the JSON")
    p.add_argument("--per-coder", type=Path, default=None,
                   help="also write one ACAT import file per coder, WITH the passages (private use only), here")
    p.add_argument("--with-text", action="store_true", help="keep the passages (private copy only)")
    args = p.parse_args(argv)

    ts, short = load_acat(args.acat.resolve())
    am = load_agreemint(args.agreemint.resolve() if args.agreemint else None)
    b = Builder(ts)
    df, _ = build(args.src, ts, b, args.with_text)
    if b.unanchored:
        print(f"ERROR: {len(b.unanchored)} target(s) not found in their passage; fix the spelling in the labels "
              f"and run again (item, target):", *b.unanchored, sep="\n  ")
        return 1

    meta = ["item_id", "subsample", "passage_id", "article_id", "outlet", "group", "double_coded", "boilerplate_only",
            "macro_category", "model_category_before_split", "sampling_weight", "model_TASD",
            *[f"{u}_comment" for u in USERS.values()]]
    cols = ["text", *meta, "Aspects", "Clause_Aspects", "Term_Aspects", "Triplet_Aspects",
            "Tuple_Annotations", "Curation_Notes"]
    for user in USERS.values():
        cols += [f"{user}_{t}" for t in CLASSIC] + [f"{user}_{short}", f"{user}_Time"]
    df = df.reindex(columns=cols, fill_value="")
    scores = agreement(am, args.src / VALIDATION_DIR / "mentions_labels.csv")
    for k, v in scores.items():
        df[k] = v

    args.out.parent.mkdir(parents=True, exist_ok=True)
    guard_csv(df).to_csv(args.out, index=False, encoding="utf-8-sig")
    if not args.no_json:
        jpath = args.json or args.out.with_suffix(".json")
        name = args.out.stem.removesuffix("_consolidated")
        payload = to_json(df[[c for c in df.columns if c not in scores]], meta, scores, name, short)
        jpath.write_text(json.dumps(payload, indent=4, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {jpath}")

    m = df["subsample"] == "mention_validation"
    col_a, col_b = f"{USERS['A']}_{short}", f"{USERS['B']}_{short}"
    n_a = sum(len(json.loads(x)) for x in df[col_a] if x)
    n_b = int((df[col_b] != "").sum())
    n_adj = int((df["Curation_Notes"] != "").sum())
    kept = "KEPT" if args.with_text else "empty"
    flagged = df.loc[df["boilerplate_only"] == 1, "item_id"].tolist()
    print(f"boilerplate-only passages (flagged, left out of the per-coder files): {flagged}")
    print(f"wrote {args.out}: {len(df)} items ({m.sum()} mention validation, {(~m).sum()} recall), "
          f"{n_b} coded by B, {n_adj} adjudicated, {n_a} tuples by A; text column {kept}")
    print("agreement (agreemint):", json.dumps(scores))
    if args.per_coder:
        texts, _ = build(args.src, ts, Builder(ts), True)
        for path in write_per_coder(texts, short, args.per_coder):
            print(f"wrote {path} (contains passages: private use only)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
