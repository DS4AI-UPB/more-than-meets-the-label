"""Numbers of a manuscript that occur in no result file."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pandas as pd

from rona_outlets.reporting.format import rnd
from rona_outlets.utils.io import load_json

NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d*\.\d+|\d+)(?![\w])")
TRIVIAL = {str(i) for i in range(11)} | {"100", "2017", "2023", "2024", "2025", "2026"}
STRIP = [
    r"%.*",
    r"\\(?:cite[pt]?|citealp|parencite|textcite|ref|label|includegraphics|input|addbibresource)"
    r"(\[[^\]]*\])*\{[^}]*\}",
    r"\\(?:begin|end)\{[^}]*\}(\{[^}]*\})?",
    r"\\setlength\{[^}]*\}\{[^}]*\}",
    r"p\{[0-9.]+\\textwidth\}|p\{[0-9.]+cm\}|width=[0-9.]+\\textwidth",
    r"\\(?:multicolumn|cmidrule)[^}]*\}",
]


def _variants(x: float) -> set[str]:
    out = set()
    if not math.isfinite(x):
        return out
    for v in (x, 100 * x, abs(x), abs(100 * x)):
        for d in range(4):
            s = rnd(v, d).lstrip("-")
            out.add(s)
            if s.startswith("0."):
                out.add(s[1:])
            whole, _, frac = s.partition(".")
            if whole.isdigit() and len(whole) > 3:
                out.add(f"{int(whole):,}" + (f".{frac}" if frac else ""))
    return out


def result_numbers(root: Path) -> set[str]:
    found: set[str] = set()
    for p in Path(root).rglob("*.csv"):
        df = pd.read_csv(p, keep_default_na=False, na_values=[""])
        for col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").dropna()
            for v in vals.unique():
                found |= _variants(float(v))
            if not len(vals):
                for cell in df[col].dropna().astype(str).unique():
                    found |= set(NUMBER.findall(cell))
    for p in Path(root).rglob("*.json"):

        def walk(o):
            if isinstance(o, dict):
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
            elif isinstance(o, (int, float)) and not isinstance(o, bool):
                found.update(_variants(float(o)))

        walk(load_json(p))
    return found


def manuscript_numbers(text: str) -> list[tuple[str, str]]:
    for pattern in STRIP:
        text = re.sub(pattern, "", text)
    out = []
    for m in NUMBER.finditer(text):
        n = m.group(1)
        if n not in TRIVIAL:
            out.append((n, text[max(0, m.start() - 50) : m.end() + 30].replace("\n", " ")))
    return out


def check(tex_files: list[Path], results: Path) -> pd.DataFrame:
    known = result_numbers(results)
    rows = []
    for f in tex_files:
        seen = set()
        for n, ctx in manuscript_numbers(Path(f).read_text(encoding="utf-8")):
            if n in seen:
                continue
            seen.add(n)
            variants = {n, n.replace(",", ""), "0" + n if n.startswith(".") else n}
            if not variants & known:
                rows.append({"file": Path(f).name, "number": n, "context": ctx})
    return pd.DataFrame(rows, columns=["file", "number", "context"])
