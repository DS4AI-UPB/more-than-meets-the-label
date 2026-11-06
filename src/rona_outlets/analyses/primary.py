"""The primary tests, as one table."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from outletwise.multiple import benjamini_hochberg as bh
from outletwise.multiple import holm

from rona_outlets.analyses.base import Context

NAME = "primary"
_SPEC = re.compile(
    r"^\s*(?P<analysis>[\w-]+)/(?P<file>[\w.-]+)(?:\[(?P<col>[\w ]+)=(?P<val>[^\]]+)\])?\s*:\s*(?P<p>\w+)\s*$"
)
EFFECTS = ("r", "pooled_diff", "diff", "mean_diff", "topic_pooled_diff", "tone_pooled_diff", "did")
EFFECT_OF = {
    "p_student": "mean_diff",
    "p_mean_student": "mean_diff",
    "p_mean": "mean_diff",
    "p_mean_cr2": "mean_diff",
    "topic_p_mean_student": "topic_mean_diff",
    "tone_p_mean_student": "tone_mean_diff",
    "p_pooled_student": "pooled_diff",
    "p_permutation": "pooled_diff",
    "topic_p_permutation": "topic_pooled_diff",
    "tone_p_permutation": "tone_pooled_diff",
    "p_permanova": "r2",
    "p_welch_wd": "r2",
    "p": "r",
}


def parse(entry: str) -> dict:
    m = _SPEC.match(entry)
    if not m:
        raise ValueError(f"[primary] tests: cannot read {entry!r} (expected 'analysis/file[col=value]: p_column')")
    return m.groupdict()


def run(ctx: Context) -> dict:
    rows, missing = [], []
    for entry in ctx.settings.primary.tests:
        spec = parse(entry)
        if not ctx.store.has(spec["analysis"], spec["file"]):
            missing.append(entry)
            continue
        t = ctx.store.read(spec["analysis"], spec["file"])
        if spec["col"]:
            t = t[t[spec["col"].strip()].astype(str) == spec["val"].strip()]
        if spec["p"] not in t.columns:
            missing.append(entry)
            continue
        key = next((c for c in ("unit", "feature", "representation") if c in t.columns), t.columns[0])
        effect = EFFECT_OF.get(spec["p"])
        if effect not in t.columns:
            effect = next((c for c in EFFECTS if c in t.columns), None)
        part = pd.DataFrame(
            {
                "family": f"{spec['analysis']}/{spec['file']}",
                "hypothesis": t[key].astype(str).to_numpy(),
                "label": t[[c for c in ("name", "label") if c in t.columns][0]].to_numpy()
                if {"name", "label"} & set(t.columns)
                else "",
                "effect_measure": effect or "",
                "effect": t[effect].to_numpy() if effect else np.nan,
                "p": pd.to_numeric(t[spec["p"]], errors="coerce").to_numpy(),
                "test": spec["p"],
            }
        )
        part["p_holm_family"] = holm(part["p"].to_numpy())
        rows.append(part)
    if not rows:
        return {"skipped": f"none of the [primary] tests has results yet: {missing}"}
    out = pd.concat(rows, ignore_index=True)
    out["p_holm_all"] = holm(out["p"].to_numpy())
    out["p_bh_all"] = bh(out["p"].to_numpy())
    ctx.store.write(NAME, "tests", out)
    return {
        "tests": len(out),
        "families": out["family"].nunique(),
        "holm_family_significant": int((out["p_holm_family"] < 0.05).sum()),
        "holm_all_significant": int((out["p_holm_all"] < 0.05).sum()),
        "missing": missing,
    }


def missing(ctx: Context) -> str | None:
    return None if ctx.settings.primary.tests else "no [primary] tests"
