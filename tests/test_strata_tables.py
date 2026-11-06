"""Rows of the stratum tables (Section S14): every comparison and macro-category, and the transfer shares."""

import pandas as pd

from rona_outlets.analyses.base import analysis_taxonomy
from rona_outlets.config import load_settings
from rona_outlets.reporting.tables import Tables
from rona_outlets.results import ResultStore


def test_strata_rows(tmp_path):
    s = load_settings("config/default.toml")
    tax = analysis_taxonomy(s)
    units = list(tax.units("all"))[:2]
    rows = []
    for comp, (a, b) in {"c1": ("established", "mass"), "c2": ("small", "mass")}.items():
        for u in units:
            for measure, p_holm in (("article share", 0.2), ("negative share", float("nan"))):
                rows.append({"unit": u, "measure": measure, "outlets_a": 21, "outlets_b": 5, "effect": 0.031,
                             "p_holm": p_holm, "comparison": comp, "group_a": a, "group_b": b})  # fmt: skip
    store = ResultStore(tmp_path)
    store.write("strata", "comparisons", pd.DataFrame(rows))
    store.write("strata", "transfer", pd.DataFrame({"group": ["unreliable"] * 3, "outlet": ["x.ro", "y.ro", "z.ro"],
                                                   "articles": [1000, 83, 1000], "called_unreliable": [0.2, 0.6, 0.1],
                                                   "stratum": ["mass", "late", "mass"]}))  # fmt: skip
    tab = Tables(store, s, tax)
    lines = tab.strata().splitlines()
    assert len(lines) == 2 * (1 + len(units))  # a heading and one row per macro-category for each comparison
    assert lines[0].startswith(r"\multicolumn{6}") and "Established vs. mass" in lines[0]
    assert all(line.count("&") == 5 for line in lines if not line.startswith(r"\multicolumn"))
    assert "3.1 & 0.20 & 3.1 & --" in lines[1]  # a NaN Holm p (no tone family) prints as a dash
    t = tab.strata_transfer().splitlines()
    assert [r.split(" & ")[1] for r in t] == [r"\ro{x.ro}", r"\ro{z.ro}", r"\ro{y.ro}"]  # mass first, by share
