"""Markdown tables of data frames."""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd


def md_table(df: pd.DataFrame, cell: Callable[[object], str] = str, max_rows: int | None = None) -> str:
    d = df if max_rows is None else df.head(max_rows)
    cols = [str(c) for c in d.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(cell(v) for v in r) + " |" for r in d.itertuples(index=False)]
    if max_rows is not None and len(df) > max_rows:
        out.append(f"| ... {len(df) - max_rows} more rows | " + " | " * (len(cols) - 1))
    return "\n".join(out)
