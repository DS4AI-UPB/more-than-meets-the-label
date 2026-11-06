"""The outlet-level tests of one measure, for both estimands, in one row."""

from __future__ import annotations

import numpy as np
from outletwise.outlet_level import (
    OutletCounts,
    bootstrap_interval,
    cr2_test,
    mann_whitney_shares,
    permutation_test,
    shift_interval,
    studentized_permutation_test,
)

from rona_outlets.config import OutletTestSettings

P_COLUMNS = ("p", "p_mean_student", "p_mean_cr2", "p_mean", "p_pooled_student", "p_pooled_cr2", "p_permutation")


def outlet_tests(c: OutletCounts, s: OutletTestSettings, seed: int, intervals: bool = True) -> dict:
    """Mann-Whitney (r, p, medians) and both estimands with all their tests; NaN where a group has < 2 outlets."""
    row = dict(mann_whitney_shares(c))
    if not c.testable():
        return row
    sm = studentized_permutation_test(c, s.permutations, seed, "mean", exact=s.exact)
    sp = studentized_permutation_test(c, s.permutations, seed, "pooled", exact=s.exact)
    cm, cp = cr2_test(c, "mean"), cr2_test(c, "pooled")
    row.update(
        mean_diff=sm["diff"],
        mean_se=sm["se"],
        p_mean_student=sm["p"],
        p_mean_cr2=cm["p"],
        df_mean_cr2=cm["df"],
        p_mean=permutation_test(c, s.permutations, seed, "mean")["p"],
        pooled_diff=sp["diff"],
        pooled_se=sp["se"],
        p_pooled_student=sp["p"],
        p_pooled_cr2=cp["p"],
        df_pooled_cr2=cp["df"],
        p_permutation=permutation_test(c, s.permutations, seed, "pooled")["p"],
    )
    if intervals:
        lo, hi = shift_interval(c, min(s.permutations, 2000), seed, studentized=True)
        blo, bhi = bootstrap_interval(c, s.bootstrap, seed)
        row.update(mean_ci_low=lo, mean_ci_high=hi, ci_low=blo, ci_high=bhi)
    return row


def add_holm(t, holm, columns=P_COLUMNS):
    for col in columns:
        if col in t.columns:
            t[f"{col}_holm"] = holm(t[col].to_numpy(dtype=float)) if len(t) else []
    return t


def effective_outlets(n) -> float:
    n = np.asarray(n, float)
    return float(n.sum() ** 2 / np.sum(n**2)) if n.sum() > 0 else float("nan")
