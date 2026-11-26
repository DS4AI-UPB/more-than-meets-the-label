"""The calibrated outlet-level tests of the revision (referee reports, 24 Oct 2026)."""

import numpy as np
import pandas as pd
import pytest
from outletwise import calibration as C
from outletwise.dispersion import concentration
from outletwise.outlet_level import (
    OutletCounts,
    cr2_test,
    shift_interval,
    studentized_permutation_test,
    studentized_permutation_values,
)
from scipy import stats

from rona_outlets.outlets import OutletRegistry


def _counts(seed=1, nb=8, na=20, mu_a=0.3, mu_b=0.3, sd_a=0.03, sd_b=0.12):
    rng = np.random.default_rng(seed)
    n = np.r_[rng.integers(30, 300, nb), rng.integers(200, 5000, na)].astype(float)
    p = np.r_[np.clip(rng.normal(mu_b, sd_b, nb), 0.01, 0.99), np.clip(rng.normal(mu_a, sd_a, na), 0.01, 0.99)]
    k = rng.binomial(n.astype(int), p).astype(float)
    return OutletCounts.from_arrays(k, n, np.r_[np.ones(nb, bool), np.zeros(na, bool)])


def test_cr2_of_the_mean_is_welch():
    c = _counts()
    s = c.shares
    b, a = s[c.is_b], s[~c.is_b]
    welch_se = np.sqrt(b.var(ddof=1) / len(b) + a.var(ddof=1) / len(a))
    r = cr2_test(c, "mean")
    assert np.isclose(r["diff"], b.mean() - a.mean())
    assert np.isclose(r["se"], welch_se)  # HC2 with one observation per cluster and equal weights
    w = stats.ttest_ind(b, a, equal_var=False)
    assert np.isclose(r["p"], w.pvalue) and np.isclose(r["t"], w.statistic)  # group working model: Welch df
    common = cr2_test(c, "mean", "common")
    assert np.isclose(common["se"], welch_se) and common["df"] > r["df"]  # one variance: too many df here


def test_cr2_pooled_difference_is_the_pooled_difference():
    c = _counts()
    r = cr2_test(c, "pooled")
    assert np.isclose(r["diff"], c.pooled_difference())
    assert r["se"] > 0 and 0 < r["p"] < 1


def test_studentized_mean_matches_welch_t():
    c = _counts(seed=3, mu_b=0.36)
    r = studentized_permutation_test(c, 2000, 1, "mean")
    s = c.shares
    t = stats.ttest_ind(s[c.is_b], s[~c.is_b], equal_var=False).statistic
    assert np.isclose(r["t"], t)
    assert np.isclose(r["diff"], c.mean_difference())
    v = studentized_permutation_values(s, c.is_b, 2000, 1)
    assert np.isclose(v["t"], t) and np.isclose(v["p"], r["p"])


def test_inverted_studentized_interval_covers_the_estimate():
    c = _counts(seed=4, mu_b=0.38)
    lo, hi = shift_interval(c, 1000, 1, studentized=True)
    assert lo < c.mean_difference() < hi


def test_plain_pooled_permutation_is_liberal_when_the_small_group_is_dispersed():
    """The situation of the referee report: few, small, dispersed outlets in one group. Under equal means, the
    plain permutation test of the pooled difference rejects too often; the studentized ones stay near alpha."""
    c = _counts(seed=7, nb=8, na=20, sd_a=0.02, sd_b=0.15)
    which = C.tests(199, 199)
    r = C.rejection_rates(c, {k: which[k] for k in ("permutation_pooled", "studentized_mean")}, sims=400, seed=2)
    assert r["size_permutation_pooled"] > 0.08
    assert r["size_studentized_mean"] < 0.09
    assert r["tau2_b"] > r["tau2_a"]


def test_null_design_holds_the_concentration_when_the_mean_moves():
    """A small, dispersed group moved to a lower mean keeps its intraclass correlation (not its raw variance), so
    the null data stay plausible; the raw-variance design is available as a sensitivity check."""
    c = _counts(seed=3, mu_a=0.02, mu_b=0.08, sd_a=0.01, sd_b=0.06, nb=10)
    d = C.group_dispersion(c)
    assert abs(concentration(d["mean_b"], C._tau2_at(d["mean_b"], "b", d, "concentration")) - d["conc_b"]) < 1e-9
    assert C._tau2_at(d["mean_a"], "b", d, "concentration") < d["tau2_b"] == C._tau2_at(d["mean_a"], "b", d, "variance")
    assert d["mean_a"] < d["mean_all"] < d["mean_b"]
    which = C.tests(199, 199)
    sub = {"studentized_mean": which["studentized_mean"]}
    held = C.rejection_rates(c, sub, sims=300, seed=4)
    raw = C.rejection_rates(c, sub, sims=300, seed=4, null_mean="a", hold="variance")
    assert held["hold"] == "concentration" and raw["hold"] == "variance"
    assert held["size_studentized_mean"] < 0.1
    with pytest.raises(ValueError):
        C.rejection_rates(c, sub, sims=10, null_mean="pooled")


def test_group_mde_grows_with_dispersion():
    test = lambda d, s: studentized_permutation_test(d, 199, s, "mean")["p"]  # noqa: E731
    tight = C.group_mde(_counts(seed=5, sd_b=0.02), test, reps=60, step=0.02, seed=1)["mde"]
    loose = C.group_mde(_counts(seed=5, sd_b=0.15), test, reps=60, step=0.02, seed=1)["mde"]
    assert tight < loose


def test_removal_lists_ignore_unknown_outlets():
    reg = OutletRegistry.from_frame(
        pd.DataFrame(
            {
                "outlet": ["a.ro", "b.ro", "c.ro"],
                "group": ["reliable", "unreliable", "unreliable"],
                "non_news": ["false", "true", "false"],
            }
        )  # fmt: skip
    )
    assert reg.select(["@group=unreliable", "-@non_news", "-gone.ro"]) == ["c.ro"]
    assert reg.select(["@non_news", "gone.ro"], strict=False) == ["b.ro"]


def test_variance_partition_is_not_credited_to_the_group_without_a_difference():
    from outletwise.clustering import variance_partition

    shares = [variance_partition(_counts(seed=i, mu_a=0.3, mu_b=0.3), n_boot=50, seed=i)["group_share"]
              for i in range(30)]  # fmt: skip
    assert np.mean(np.asarray(shares) == 0) >= 0.4  # without the correction (E[d^2] = Var d > 0) none was zero
    r = variance_partition(_counts(seed=2, mu_b=0.45, sd_b=0.05), n_boot=200, seed=1)
    assert r["group_share"] > 0.3 and r["standardized_difference"] > 1
    assert r["group_share_low"] <= r["group_share"] <= r["group_share_high"]
    assert 0 <= r["group_share_balanced"] <= 1


def test_studentized_test_is_exact_when_groups_are_constant_and_shift_invariant():
    x = np.r_[np.full(5, 1e7 + 1.0), np.full(6, 1e7)]
    is_b = np.r_[np.ones(5, bool), np.zeros(6, bool)]
    r = studentized_permutation_values(x, is_b, 999, 1)
    assert np.isinf(r["t"]) and r["se"] == 0 and r["p"] < 0.01
    rng = np.random.default_rng(3)
    y = rng.normal(0, 1, 17)
    is_b = np.r_[np.ones(8, bool), np.zeros(9, bool)]
    a, b = studentized_permutation_values(y, is_b, 99, 1), studentized_permutation_values(y + 1e7, is_b, 99, 1)
    assert np.isclose(a["t"], b["t"], rtol=1e-6) and a["p"] == b["p"]
