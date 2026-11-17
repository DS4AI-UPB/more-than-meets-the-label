"""Hand validation of the model's labels: import, check, compare, adjudicate, standardize and export the workbooks."""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import sys
import unicodedata
from pathlib import Path

import openpyxl
from openpyxl.cell.rich_text import CellRichText, TextBlock
from openpyxl.cell.text import InlineFont
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

CATEGORIES = [
    ("GUVERNARE", "Governance and public administration", "Politics and governance"),
    ("POLITICA_ALEGERI", "Party politics and elections", "Politics and governance"),
    ("PARLAMENT_LEGISLATIE", "Parliament and legislation", "Politics and governance"),
    ("JUSTITIE_CORUPTIE", "Justice, rule of law and corruption", "Justice and public order"),
    ("ORDINE_PUBLICA", "Public order and safety", "Justice and public order"),
    ("ECONOMIE", "Economy", "Economy, public finance and infrastructure"),
    ("FISCAL_BUGET", "Taxes, budget and public incomes", "Economy, public finance and infrastructure"),
    ("INFRASTRUCTURA", "Infrastructure and transport", "Economy, public finance and infrastructure"),
    ("ENERGIE_MEDIU", "Energy, environment and climate", "Economy, public finance and infrastructure"),
    ("APARARE_SECURITATE", "Defence and national security", "Geopolitics and security"),
    ("RELATII_EXTERNE_UE", "Foreign relations and the European Union", "Geopolitics and security"),
    ("RUSIA_UCRAINA", "Russia and the war in Ukraine", "Geopolitics and security"),
    ("SANATATE", "Health", "Society and public services"),
    ("EDUCATIE", "Education", "Society and public services"),
    ("SOCIETATE", "Society and social groups", "Society and public services"),
    ("SUVERANITATE_IDENTITATE", "Sovereignty and national identity", "Identity, sovereignty and values"),
    ("RELIGIE_VALORI", "Religion and values", "Identity, sovereignty and values"),
    ("MEDIA_INFORMARE", "Media and information", "Information, media and science"),
    ("STIINTA_TEHNOLOGIE", "Science and technology", "Information, media and science"),
    ("SPORT", "Sport", "Culture, sport and leisure"),
    ("CULTURA_ARTE", "Culture and the arts", "Culture, sport and leisure"),
    ("ISTORIE_PATRIMONIU", "History and heritage", "Culture, sport and leisure"),
    ("TURISM_TIMP_LIBER", "Tourism, food and leisure", "Culture, sport and leisure"),
    ("VIATA_PRIVATA_CELEBRITATI", "Celebrities and private life", "Culture, sport and leisure"),
    ("STIL_DE_VIATA_CONSUM", "Lifestyle and consumer goods", "Culture, sport and leisure"),
    ("NONE", "No category fits: say why in the comment", ""),
]
CATEGORY_IDS = [c[0] for c in CATEGORIES]
POLARITIES = ["negative", "neutral", "positive"]
STATUSES = ["done", "no targets"]
SLOTS = 15
LABELS_FILE = "validation_labels.csv"
RECALL_FILE = "validation_recall_labels.csv"
MENTION_COLS = ["item_id", "coder", "target", "category_human", "polarity_human", "comment", "double_coded"]
RECALL_COLS = ["item_id", "coder", "target", "category_human", "polarity_human", "comment"]
ADJUDICATION_README = [
    "Adjudication of the double-coded items on which coders A and B disagree",
    "Sheet 'items' lists only the disagreements. For each row, the two coders (or a third person) read the passage and "
    "the codebook together and choose the final category and polarity in the yellow columns category_final and "
    "polarity_final. A short comment on the reason helps.",
    "Do not change coder A's or coder B's own files: the agreement between them (Krippendorff's alpha) is computed "
    "from their independent labels.",
    "When every row has a final label: python collect_labels.py FOLDER export",
]


class Folder:
    def __init__(self, root: Path):
        self.root = root
        self.practice = {c: root / "0_practice" / f"practice_coder_{c}.xlsx" for c in "AB"}
        self.recall = root / "1_recall_coder_A.xlsx"
        self.mentions = {"A": root / "2_mentions_coder_A.xlsx", "B": root / "3_mentions_coder_B.xlsx"}
        self.adjudication = root / "4_adjudication.xlsx"
        self.standardized = root / "standardized"


def label_problems(
    cat: str, pol: str, comment: str, required: bool = False, none_needs_comment: bool = True
) -> list[str]:
    out = []
    if (cat or required) and cat not in CATEGORY_IDS:
        out.append(f"unknown category '{cat}'")
    if (pol or required) and pol not in POLARITIES:
        out.append(f"unknown polarity '{pol}'")
    if bool(cat) != bool(pol):
        out.append("category and polarity must both be filled")
    if none_needs_comment and cat == "NONE" and not comment:
        out.append("NONE needs a comment that says why")
    return out


def _cell(v) -> str:
    return "" if v is None else str(v).strip()


def _rows(path: Path, sheet: str) -> list[tuple[int, dict]]:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    if sheet not in wb.sheetnames:
        sys.exit(f"{path.name}: no sheet named '{sheet}' (do not rename the sheets)")
    rows = wb[sheet].iter_rows(values_only=True)
    head = [_cell(h) for h in next(rows)]
    out = [(i, dict(zip(head, (_cell(v) for v in row)))) for i, row in enumerate(rows, 2)]
    wb.close()
    return [(i, r) for i, r in out if r.get("item_id")]


def read_items(path: Path) -> tuple[dict[str, dict], list[str]]:
    out, problems = {}, []
    for i, r in _rows(path, "items"):
        cat, pol, comment = (
            r.get("category_human", "").upper(),
            r.get("polarity_human", "").lower(),
            r.get("comment", ""),
        )
        problems += [f"row {i} ({r['item_id']}): {p}" for p in label_problems(cat, pol, comment)]
        out[r["item_id"]] = {
            "category": cat,
            "polarity": pol,
            "comment": comment,
            "target": r.get("target", ""),
            "passage": r.get("passage", ""),
        }
    return out, problems


def read_passages(path: Path) -> tuple[dict[str, dict], list[str]]:
    out, problems = {}, []
    for i, r in _rows(path, "passages"):
        where, status, comment = f"row {i} ({r['item_id']})", r.get("status", "").lower(), r.get("comment", "")
        if status and status not in STATUSES:
            problems.append(f"{where}: unknown status '{status}'")
        targets = []
        for k in range(1, SLOTS + 1):
            t = r.get(f"target_{k}", "")
            c, p = r.get(f"category_{k}", "").upper(), r.get(f"polarity_{k}", "").lower()
            if not (t or c or p):
                continue
            slot = label_problems(c, p, comment, required=True) + ([] if t else ["no target"])
            problems += [f"{where}: slot {k}: {x}" for x in slot]
            targets.append((t, c, p))
        if status == "no targets" and targets:
            problems.append(f"{where}: status 'no targets' but targets are filled in")
        if status == "done" and not targets:
            problems.append(f"{where}: status 'done' but no target (use 'no targets')")
        if targets and not status:
            problems.append(f"{where}: targets filled in but no status (set 'done' when finished)")
        out[r["item_id"]] = {"status": status, "targets": targets, "comment": comment}
    return out, problems


def read_adjudication(path: Path) -> tuple[dict[str, dict], list[str]]:
    out, problems = {}, []
    for i, r in _rows(path, "items"):
        cat, pol = r.get("category_final", "").upper(), r.get("polarity_final", "").lower()
        comment = r.get("comment", "")
        problems += [
            f"row {i} ({r['item_id']}): {p}" for p in label_problems(cat, pol, comment, none_needs_comment=False)
        ]
        out[r["item_id"]] = {"category": cat, "polarity": pol, "comment": comment}
    return out, problems


def item_done(x: dict) -> bool:
    return bool(x["category"]) and bool(x["polarity"])


def passage_done(x: dict) -> bool:
    return x["status"] in STATUSES


def require_clean(problems: list[str]) -> None:
    if problems:
        sys.exit("Fix the problems that `collect_labels.py FOLDER status` lists first.")


def _norm_words(s: str) -> set[str]:
    s = unicodedata.normalize("NFKD", str(s).lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return {w for w in "".join(ch if ch.isalnum() else " " for ch in s).split() if len(w) > 2}


def same_target(a: str, b: str) -> bool:
    wa, wb = _norm_words(a), _norm_words(b)
    if not wa or not wb:
        return False
    return wa <= wb or wb <= wa or len(wa & wb) / len(wa | wb) >= 0.5


def recall_rows(coder: str, passages: dict[str, dict]) -> list[list]:
    rows = []
    for k in sorted(passages):
        x = passages[k]
        if x["status"] == "no targets":
            rows.append([k, coder, "", "", "", x["comment"]])
        if x["status"] == "done":
            rows += [[k, coder, t, c, p, x["comment"]] for t, c, p in x["targets"]]
    return rows


def write_csv(path: Path, cols: list[str], rows: list[list], encoding: str = "utf-8") -> None:
    with path.open("w", encoding=encoding, newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)
    print(f"  {path}: {len(rows)} rows")


def _long_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [{k: (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]


def long_mentions(path: Path, workbook: dict[str, dict], problems: list[str], notes: list[str]) -> dict[str, tuple]:
    out = {}
    for r in _long_csv(path):
        k = r["item_id"]
        if k in out:
            problems.append(f"{path.name} {k}: listed twice")
        cat, pol, comment = r["category"].upper(), r["polarity"].lower(), r.get("comment", "")
        problems += [f"{path.name} {k}: {p}" for p in label_problems(cat, pol, comment, required=True)]
        if k in workbook and workbook[k]["target"] != r["target"]:
            notes.append(f"{path.name} {k}: target {r['target']!r} differs from the workbook's; the workbook's is kept")
        out[k] = (cat, pol, comment)
    missing, unknown = set(workbook) - set(out), set(out) - set(workbook)
    if missing or unknown:
        problems.append(f"{path.name}: {len(missing)} items of the workbook missing, {len(unknown)} not in it")
    return out


def long_recall(path: Path, workbook: dict[str, dict], problems: list[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in _long_csv(path):
        k, status, comment = r["item_id"], r["status"].lower(), r.get("comment", "")
        p = out.setdefault(k, {"status": status, "targets": [], "comment": comment})
        if status != p["status"]:
            problems.append(f"{path.name} {k}: two statuses, '{p['status']}' and '{status}'")
        if comment and comment != p["comment"]:
            problems.append(f"{path.name} {k}: two comments")
        if status not in STATUSES:
            problems.append(f"{path.name} {k}: unknown status '{status}'")
        if status == "no targets":
            if r["target"] or r["category"] or r["polarity"]:
                problems.append(f"{path.name} {k}: 'no targets' but a target is filled in")
            continue
        cat, pol = r["category"].upper(), r["polarity"].lower()
        where = f"{path.name} {k} {r['target']!r}"
        problems += [f"{where}: {x}" for x in label_problems(cat, pol, comment, required=True)]
        p["targets"].append((r["target"], cat, pol))
    for k, p in out.items():
        if len(p["targets"]) > SLOTS:
            problems.append(f"{path.name} {k}: {len(p['targets'])} targets, the workbook has {SLOTS} slots")
    if set(out) != set(workbook):
        problems.append(f"{path.name}: the passages differ from the workbook's")
    return out


def _columns(ws) -> dict[str, int]:
    return {c.value: c.column for c in ws[1]}


def write_items(path: Path, labels: dict[str, tuple]) -> None:
    wb = openpyxl.load_workbook(path, rich_text=True)
    ws = wb["items"]
    col = _columns(ws)
    for r in range(2, ws.max_row + 1):
        k = ws.cell(r, col["item_id"]).value
        if k in labels:
            for name, v in zip(("category_human", "polarity_human", "comment"), labels[k]):
                ws.cell(r, col[name]).value = v or None
    wb.save(path)


def write_passages(path: Path, passages: dict[str, dict]) -> None:
    wb = openpyxl.load_workbook(path, rich_text=True)
    ws = wb["passages"]
    col = _columns(ws)
    for r in range(2, ws.max_row + 1):
        p = passages.get(ws.cell(r, col["item_id"]).value)
        if p is None:
            continue
        ws.cell(r, col["status"]).value = p["status"]
        ws.cell(r, col["comment"]).value = p["comment"] or None
        for k in range(1, SLOTS + 1):
            slot = p["targets"][k - 1] if k <= len(p["targets"]) else (None, None, None)
            for name, v in zip(("target", "category", "polarity"), slot):
                ws.cell(r, col[f"{name}_{k}"]).value = v
    wb.save(path)


def cmd_import(f: Folder, args) -> int:
    if not (args.mentions or args.recall):
        sys.exit("import needs --mentions, --recall or both")
    problems, notes = [], []
    items, p1 = read_items(f.mentions["A"])
    passages, p2 = read_passages(f.recall)
    mentions = long_mentions(args.mentions, items, problems, notes) if args.mentions else {}
    recall = long_recall(args.recall, passages, problems) if args.recall else {}
    if mentions and f.mentions["B"].exists():
        b = {k for k, x in read_items(f.mentions["B"])[0].items() if item_done(x)}
        flags = {r["item_id"]: r.get("in_coder_B_subset", "") for r in _long_csv(args.mentions)}
        bad = sorted(k for k, v in flags.items() if v not in ("", "0", "1"))
        if bad:
            notes.append(f"{args.mentions.name}: in_coder_B_subset is not 0 or 1 for {bad}; it is not used")
        if {k for k, v in flags.items() if v == "1"} != b:
            notes.append(f"{args.mentions.name}: in_coder_B_subset differs from coder B's workbook; it is not used")
    filled = []
    if mentions and any(item_done(x) or x["comment"] for x in items.values()):
        filled.append(f.mentions["A"].name)
    if recall and any(x["status"] or x["targets"] for x in passages.values()):
        filled.append(f.recall.name)
    for n in notes:
        print("note:", n)
    if problems:
        print(f"{len(problems)} problem(s); nothing written:")
        for p in problems[:40]:
            print("   ", p)
        return 1
    if filled and not args.force:
        sys.exit(f"{', '.join(filled)} has labels already; --force overwrites them.")
    if mentions:
        write_items(f.mentions["A"], mentions)
        back, p1 = read_items(f.mentions["A"])
        bad = [k for k, v in mentions.items() if (back[k]["category"], back[k]["polarity"], back[k]["comment"]) != v]
        print(f"{f.mentions['A'].name}: {len(mentions)} items written, {len(bad)} differ when read back")
        problems += bad
    if recall:
        write_passages(f.recall, recall)
        back, p2 = read_passages(f.recall)
        bad = [k for k, v in recall.items() if back[k] != v]
        print(f"{f.recall.name}: {len(recall)} passages written, {len(bad)} differ when read back")
        problems += bad
    for p in p1 + p2:
        print("   ", p)
    return 1 if problems or p1 or p2 else 0


def _report(name: str, done: int, total: int, problems: list[str]) -> bool:
    print(f"{name}: {done} of {total} done" + (f", {len(problems)} problem(s)" if problems else ""))
    for p in problems[:25]:
        print(f"    {p}")
    if len(problems) > 25:
        print(f"    ... and {len(problems) - 25} more")
    return not problems


def cmd_status(f: Folder, _args) -> int:
    ok = True
    for path in f.practice.values():
        if path.exists():
            items, p1 = read_items(path)
            pas, p2 = read_passages(path)
            done = sum(map(item_done, items.values())) + sum(map(passage_done, pas.values()))
            ok &= _report(f"0_practice/{path.name}", done, len(items) + len(pas), p1 + p2)
    if f.recall.exists():
        pas, probs = read_passages(f.recall)
        ok &= _report(f.recall.name, sum(map(passage_done, pas.values())), len(pas), probs)
    for path in f.mentions.values():
        if path.exists():
            items, probs = read_items(path)
            ok &= _report(path.name, sum(map(item_done, items.values())), len(items), probs)
    if f.adjudication.exists():
        adj, probs = read_adjudication(f.adjudication)
        ok &= _report(f.adjudication.name, sum(map(item_done, adj.values())), len(adj), probs)
    return 0 if ok else 1


def cmd_practice(f: Folder, _args) -> int:
    for path in f.practice.values():
        if not path.exists():
            sys.exit(f"missing {path}")
    (ia, pa), (ib, pb) = read_items(f.practice["A"]), read_items(f.practice["B"])
    (sa, qa), (sb, qb) = read_passages(f.practice["A"]), read_passages(f.practice["B"])
    require_clean(pa + pb + qa + qb)
    both = [k for k in ia if item_done(ia[k]) and k in ib and item_done(ib[k])]
    if not both:
        sys.exit("No practice item has been labelled by both coders yet.")
    same_c = sum(ia[k]["category"] == ib[k]["category"] for k in both)
    same_p = sum(ia[k]["polarity"] == ib[k]["polarity"] for k in both)
    print(f"Items labelled by both: {len(both)}")
    print(f"  same category: {same_c} ({same_c / len(both):.0%}); same polarity: {same_p} ({same_p / len(both):.0%})")
    rows = []
    for k in both:
        a, b = ia[k], ib[k]
        if (a["category"], a["polarity"]) != (b["category"], b["polarity"]):
            rows.append([k, a["target"], a["category"], a["polarity"], b["category"], b["polarity"]])
            print(
                f"  {k}  {a['target']!r}: A {a['category']} / {a['polarity']}  -  B {b['category']} / {b['polarity']}"
            )
    for k in sa:
        if passage_done(sa[k]) and k in sb and passage_done(sb[k]):
            ta, tb = sa[k]["targets"], sb[k]["targets"]
            used = set()
            for t in ta:
                j = next((j for j, u in enumerate(tb) if j not in used and same_target(t[0], u[0])), None)
                if j is not None:
                    used.add(j)
            print(f"  passage {k}: A listed {len(ta)} targets, B {len(tb)}, {len(used)} in common")
            only_a = [t[0] for t in ta if not any(same_target(t[0], u[0]) for u in tb)]
            only_b = [u[0] for u in tb if not any(same_target(u[0], t[0]) for t in ta)]
            if only_a or only_b:
                print(f"      only A: {only_a}; only B: {only_b}")
    out = f.root / "0_practice" / "practice_disagreements.csv"
    cols = ["item_id", "target", "category_A", "polarity_A", "category_B", "polarity_B"]
    write_csv(out, cols, rows, "utf-8-sig")
    print("Discuss each disagreement with the codebook before going on.")
    return 0


def _row_height(text: str, width: float) -> float:
    per_line = max(width * 1.15, 10)
    lines = sum(max(1, math.ceil(len(part) / per_line)) for part in str(text).split("\n"))
    return min(409, max(30, 15 * lines + 6))


def _rich(text: str, target: str):
    i = text.lower().find(str(target).lower()) if target else -1
    if i < 0:
        return text
    j = i + len(target)
    parts = [p for p in (text[:i],) if p] + [TextBlock(InlineFont(b=True, color="C00000"), text[i:j])]
    if text[j:]:
        parts.append(text[j:])
    return CellRichText(*parts)


def _validation(ws, formula: str, cells: str) -> None:
    dv = DataValidation(
        type="list",
        formula1=formula,
        allow_blank=True,
        showErrorMessage=True,
        errorTitle="Not in the list",
        error="Choose a value from the drop-down list.",
    )
    ws.add_data_validation(dv)
    dv.add(cells)


def _header(ws, names: list[str], widths: list[float]) -> None:
    ws.append(names)
    for i, (cell, w) in enumerate(zip(ws[1], widths), 1):
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="DDEBF7")
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[get_column_letter(i)].width = w


def adjudication_workbook(rows: list[list], passages: list[str]):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "README"
    ws.column_dimensions["A"].width = 120
    for i, line in enumerate(ADJUDICATION_README, 1):
        c = ws.cell(i, 1, line)
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws["A1"].font = Font(bold=True, size=13)
    ws = wb.create_sheet("items")
    names = ["item_id", "passage", "target", "category_A", "polarity_A", "comment_A", "category_B", "polarity_B"]
    names += ["comment_B", "category_final", "polarity_final", "comment"]
    _header(ws, names, [9, 80, 22, 24, 11, 24, 24, 11, 24, 26, 14, 30])
    top, fill = Alignment(wrap_text=True, vertical="top"), PatternFill("solid", fgColor="FFF2CC")
    for r, (vals, passage) in enumerate(zip(rows, passages), 2):
        for c, v in enumerate(vals, 1):
            ws.cell(r, c, v).alignment = top
        ws.cell(r, 2).value = _rich(passage, vals[2])
        for c in (10, 11, 12):
            ws.cell(r, c).fill = fill
        ws.row_dimensions[r].height = _row_height(passage, 80)
    n = max(len(rows) + 1, 2)
    _validation(ws, f"=lists!$A$1:$A${len(CATEGORY_IDS)}", f"J2:J{n}")
    _validation(ws, "=lists!$B$1:$B$3", f"K2:K{n}")
    ws.freeze_panes = "C2"
    ws = wb.create_sheet("categories")
    _header(ws, ["Category", "Name", "Macro-category"], [28, 40, 40])
    for c in CATEGORIES:
        ws.append(list(c))
    ws.freeze_panes = "B2"
    ws = wb.create_sheet("lists")
    for i, c in enumerate(CATEGORY_IDS, 1):
        ws.cell(i, 1, c)
    for i, p in enumerate(POLARITIES, 1):
        ws.cell(i, 2, p)
    ws.sheet_state = "hidden"
    return wb


def cmd_adjudication(f: Folder, args) -> int:
    if f.adjudication.exists() and not args.force:
        sys.exit(f"{f.adjudication.name} exists already; it may hold your decisions. Use --force to draw it again.")
    (a, pa), (b, pb) = read_items(f.mentions["A"]), read_items(f.mentions["B"])
    require_clean(pa + pb)
    missing = [k for k in b if not item_done(b[k]) or k not in a or not item_done(a[k])]
    if missing:
        sys.exit(f"{len(missing)} double-coded items are not labelled by both coders yet (e.g. {missing[:5]}).")
    dis = [k for k in b if (a[k]["category"], a[k]["polarity"]) != (b[k]["category"], b[k]["polarity"])]
    n_cat = sum(a[k]["category"] != b[k]["category"] for k in b)
    n_pol = sum(a[k]["polarity"] != b[k]["polarity"] for k in b)
    print(f"{len(b)} double-coded items; A and B disagree on {len(dis)} (category {n_cat}, polarity {n_pol}).")
    rows = [
        [k, None, a[k]["target"], a[k]["category"], a[k]["polarity"], a[k]["comment"]]
        + [b[k]["category"], b[k]["polarity"], b[k]["comment"], "", "", ""]
        for k in dis
    ]
    adjudication_workbook(rows, [a[k]["passage"] for k in dis]).save(f.adjudication)
    print(f"Wrote {f.adjudication}")
    return 0


def cmd_standardize(f: Folder, _args) -> int:
    (a, pa), (b, pb), (rec, pr) = read_items(f.mentions["A"]), read_items(f.mentions["B"]), read_passages(f.recall)
    require_clean(pa + pb + pr)
    a = {k: x for k, x in a.items() if item_done(x)}
    b = {k: x for k, x in b.items() if item_done(x)}
    if not set(b) <= set(a):
        sys.exit(f"coder B has {len(set(b) - set(a))} labelled items that coder A has not labelled")
    prac_items, prac_pas = {}, {}
    for coder, path in f.practice.items():
        if path.exists():
            (it, p1), (pas, p2) = read_items(path), read_passages(path)
            require_clean(p1 + p2)
            prac_items[coder] = {k: x for k, x in it.items() if item_done(x)}
            prac_pas[coder] = pas
            if not prac_items[coder] and not any(map(passage_done, pas.values())):
                print(f"note: {path.relative_to(f.root)} is empty, coder {coder} has no practice labels")
    f.standardized.mkdir(exist_ok=True)
    print("Wrote:")
    rows = []
    for k in sorted(a):
        rows.append([k, "A", a[k]["target"], a[k]["category"], a[k]["polarity"], a[k]["comment"], int(k in b)])
        if k in b:
            rows.append([k, "B", a[k]["target"], b[k]["category"], b[k]["polarity"], b[k]["comment"], 1])
    write_csv(f.standardized / "mentions_labels.csv", MENTION_COLS, rows)
    write_csv(f.standardized / "recall_labels.csv", RECALL_COLS, recall_rows("A", rec))
    both = set.intersection(*map(set, prac_items.values())) if len(prac_items) > 1 else set()
    rows = [
        [k, c, x["target"], x["category"], x["polarity"], x["comment"], int(k in both)]
        for k in sorted({k for v in prac_items.values() for k in v})
        for c, items in sorted(prac_items.items())
        if k in items
        for x in [items[k]]
    ]
    write_csv(f.standardized / "practice_mentions_labels.csv", MENTION_COLS, rows)
    rows = sorted((r for c, pas in sorted(prac_pas.items()) for r in recall_rows(c, pas)), key=lambda r: r[:2])
    write_csv(f.standardized / "practice_recall_labels.csv", RECALL_COLS, rows)
    print(f"Double-coded mention items: {len(b)} (coder A {len(a)}, coder B {len(b)}).")
    return 0


def r1(alpha: float) -> str:
    if alpha >= 0.80:
        return "reliable (R1: alpha >= .80)"
    if alpha >= 0.667:
        return "usable, with a caution in the text (R1: .667 to .80)"
    return "not a firm standard (R1: below .667, case D)"


def is_double(row: dict) -> bool:
    return str(row.get("double_coded")) == "1"


def cmd_agreement(f: Folder, _args) -> int:
    import agreemint as am

    src, out = f.standardized / "mentions_labels.csv", f.standardized / "agreement"
    if not src.exists():
        sys.exit(f"missing {src}: run the command standardize first")
    out.mkdir(parents=True, exist_ok=True)
    print(f"agreemint {am.__version__}")
    for name, scale in (("category", CATEGORY_IDS), ("polarity", POLARITIES)):
        scheme = am.labels(categories=scale, headline="krippendorff_alpha")
        fields = {"label": f"{name}_human"}
        ag = am.Agreement.read(src, scheme, item="item_id", annotator="coder", fields=fields, where=is_double)
        rep = ag.report()
        caption = f"Agreement between the coders on the {name}."
        (out / f"{name}_report.md").write_text(rep.to_markdown(), encoding="utf-8")
        (out / f"{name}_table.tex").write_text(rep.to_latex(label=f"tab:agreement-{name}", caption=caption), "utf-8")
        (out / f"{name}_methods.txt").write_text(rep.methods(), encoding="utf-8")
        report = json.dumps(rep.to_dict(), indent=2, ensure_ascii=False, default=str)
        (out / f"{name}_report.json").write_text(report, encoding="utf-8")
        ag.audit(out / f"{name}_audit.html", title=f"Hand validation: coder A vs coder B, {name}")
        alpha = ag.alpha()
        lo, hi = ag.alpha_interval().krippendorff_alpha_ci
        print(f"\n{name}:")
        print(f"  Krippendorff's alpha {alpha:.3f} [95% CI {lo:.3f}, {hi:.3f}]  -> {r1(alpha)}")
        print(f"  Cohen's kappa {ag.cohen():.3f}, Gwet's AC1 {ag.gwet_ac1():.3f}, raw agreement {ag.observed():.3f}")
    pairs: dict[str, dict] = {}
    with src.open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if is_double(r):
                pairs.setdefault(r["item_id"], {})[r["coder"]] = r
    rows = []
    for k, x in sorted(pairs.items()):
        a, b = x["A"], x["B"]
        on = [n for n in ("category", "polarity") if a[f"{n}_human"] != b[f"{n}_human"]]
        if on:
            labels = [a["category_human"], a["polarity_human"], b["category_human"], b["polarity_human"]]
            rows.append([k, a["target"], *labels, "+".join(on)])
    cols = ["item_id", "target", "category_A", "polarity_A", "category_B", "polarity_B", "differs_on"]
    write_csv(out / "disagreements.csv", cols, rows, "utf-8-sig")
    print(f"\n{len(rows)} of {len(pairs)} double-coded items differ on the category or the polarity.")
    return 0


def cmd_export(f: Folder, args) -> int:
    for path in (f.mentions["A"], f.recall):
        if not path.exists():
            sys.exit(f"missing {path}")
    a, pa = read_items(f.mentions["A"])
    b, pb = read_items(f.mentions["B"]) if f.mentions["B"].exists() else ({}, [])
    rec, pr = read_passages(f.recall)
    adj, padj = read_adjudication(f.adjudication) if f.adjudication.exists() else ({}, [])
    require_clean(pa + pb + pr + padj)
    open_ = {
        "coder A, mentions": sum(not item_done(x) for x in a.values()),
        "coder B, mentions": sum(not item_done(x) for x in b.values()),
        "coder A, recall": sum(not passage_done(x) for x in rec.values()),
    }
    if b and not adj:
        print("Warning: no 4_adjudication.xlsx yet; where A and B disagree, the analysis uses coder A's label.")
    pending = sum(not item_done(x) for x in adj.values())
    if pending:
        print(f"Warning: {pending} disagreements are not adjudicated yet; coder A's label is used for them.")
    if any(open_.values()) and not args.allow_incomplete:
        print("Not finished: " + ", ".join(f"{k} {v} open" for k, v in open_.items() if v))
        print("Export anyway with --allow-incomplete (only the finished rows are written).")
        return 1
    rows = [
        [k, coder, x["category"], x["polarity"], x["comment"]]
        for coder, items in (("A", a), ("B", b), ("adjudicated", adj))
        for k, x in items.items()
        if item_done(x)
    ]
    out = args.out or f.root.parent
    print("Wrote:")
    write_csv(out / LABELS_FILE, ["item_id", "coder", "category_human", "polarity_human", "comment"], rows)
    write_csv(out / RECALL_FILE, RECALL_COLS, recall_rows("A", rec))
    print("Next: rona-outlets run --only validation")
    return 0


def main(argv: list[str] | None = None) -> int:
    with contextlib.suppress(AttributeError):
        sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, help="the hand-validation folder with the coders' workbooks")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="progress and invalid entries in every workbook").set_defaults(func=cmd_status)
    sub.add_parser("practice", help="agreement of the two coders on the practice items").set_defaults(func=cmd_practice)
    p = sub.add_parser("import", help="fill coder A's workbooks from labels that arrived as long CSV files")
    p.add_argument("--mentions", type=Path, help="mention labels: item_id, target, category, polarity, comment")
    p.add_argument("--recall", type=Path, help="recall labels: item_id, status, target, category, polarity, comment")
    p.add_argument("--force", action="store_true", help="overwrite labels already in the workbooks")
    p.set_defaults(func=cmd_import)
    p = sub.add_parser("adjudication", help="4_adjudication.xlsx: the double-coded items on which A and B disagree")
    p.add_argument("--force", action="store_true", help="draw 4_adjudication.xlsx again (loses decisions in it)")
    p.set_defaults(func=cmd_adjudication)
    sub.add_parser("standardize", help="every coder's labels in one long format, in standardized/").set_defaults(
        func=cmd_standardize
    )
    sub.add_parser("agreement", help="coder A vs coder B with agreemint, in standardized/agreement/").set_defaults(
        func=cmd_agreement
    )
    p = sub.add_parser("export", help=f"{LABELS_FILE} and {RECALL_FILE} for `rona-outlets run --only validation`")
    p.add_argument("--allow-incomplete", action="store_true", help="export the finished rows even if some are open")
    p.add_argument("--out", type=Path, help="folder of the exported files (default: the parent of FOLDER, data/)")
    p.set_defaults(func=cmd_export)
    args = ap.parse_args(argv)
    if not args.folder.is_dir():
        sys.exit(f"no folder {args.folder}")
    return args.func(Folder(args.folder), args)


if __name__ == "__main__":
    raise SystemExit(main())
