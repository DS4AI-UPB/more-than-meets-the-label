"""The checks added after the pre-submission review of 29 Oct 2026: W*_d, inverted partition intervals, small-alpha
rates, the parametric-bootstrap LR test, the fixed-outlet target, thresholds, the tipping point, topics from random
passages."""

import numpy as np
import pandas as pd
import pytest
from outletwise import simstudy as SS
from outletwise.betabinomial import betabinomial_bootstrap_test
from outletwise.calibration import rejection_rates
from outletwise.calibration import tests as calibration_tests
from outletwise.clustering import variance_partition
from outletwise.multivariate import welch_wd
from outletwise.outlet_level import OutletCounts
from scipy.spatial.distance import cdist

from rona_outlets.analyses.robustness import fixed_outlets, thresholds, tipping
from rona_outlets.analyses.selection import group_tests, topic_agreement, typical_test
from rona_outlets.data import schema as S
from rona_outlets.outlets import RELIABLE, UNRELIABLE


def _counts(seed=1, shift=0.0):
    rng = np.random.default_rng(seed)
    n = np.full(31, 400)
    is_b = np.r_[np.zeros(21, bool), np.ones(10, bool)]
    p = np.where(is_b, rng.beta(3 * (0.3 + shift) / (0.7 - shift), 3, 31), rng.beta(30, 70, 31))
    return OutletCounts.from_arrays(rng.binomial(n, np.clip(p, 0, 1)), n, is_b, [f"o{i:02d}" for i in range(31)])


def test_welch_wd_equals_the_euclidean_welch_statistic():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (12, 3)), rng.normal(0.8, 2.5, (6, 3))])
    is_b = np.r_[np.zeros(12, bool), np.ones(6, bool)]
    r = welch_wd(cdist(X, X), is_b, 199, 1)
    ca, cb = X[~is_b].mean(0), X[is_b].mean(0)
    sa, sb = ((X[~is_b] - ca) ** 2).sum() / 11, ((X[is_b] - cb) ** 2).sum() / 5
    assert r["welch_wd"] == pytest.approx(((cb - ca) ** 2).sum() / (sa / 12 + sb / 6))
    assert 0 < r["p_welch_wd"] <= 1


def test_partition_intervals_come_from_the_inverted_test():
    r = variance_partition(_counts(), n_boot=200, seed=1, n_perm=500)
    assert r["difference_low"] < r["difference_high"]
    assert 0 <= r["group_share_low"] <= r["group_share_high"] <= 1
    assert "group_share_boot_low" in r and "standardized_difference_boot_high" in r
    if r["difference_low"] <= 0 <= r["difference_high"]:
        assert r["group_share_low"] == 0


def test_rejection_rates_record_small_alphas():
    which = {k: v for k, v in calibration_tests(99, 99).items() if k in ("studentized_mean", "cr2_mean")}
    r = rejection_rates(_counts(), which, sims=20, seed=2, tail_alphas=(0.01, 0.005))
    assert {"size_studentized_mean_0.01", "size_cr2_mean_0.005"} <= set(r)
    assert r["size_studentized_mean_0.005"] <= r["size_studentized_mean_0.01"] <= r["size_studentized_mean"]


def test_bootstrap_lr_test_and_its_simulations():
    r = betabinomial_bootstrap_test(_counts(), reps=19, seed=3)
    assert r["reps"] > 0 and 0 < r["p_boot"] <= 1
    cell = SS.Cell(5, 5, 4, 1.5, 0.0, "beta")
    b = SS.run_bootstrap_lrt(cell, outer=2, reps=9, seed=1)
    assert {"reject_betabinomial_chi2", "reject_betabinomial_bootstrap"} <= set(b)
    t = SS.run_tails(cell, sims=5, seed=1, n_perm=99)
    assert t["reject_studentized_mean_0.005"] <= t["reject_studentized_mean_0.05"]


def test_fixed_outlets_thresholds_and_tipping():
    items = [("U", "article share", _counts(4, 0.15)), ("V", "negative share", _counts(5))]
    f = fixed_outlets(items)
    assert f["se_within"].gt(0).all() and f["p_holm"].notna().all()
    th = thresholds(items, (30, 1000), n_perm=199, seed=1)
    assert set(th["min_units"]) == {30, 1000}
    assert (th.loc[th["min_units"] == 1000, "outlets_a"] == 0).all()  # no outlet has 1,000 units
    tp = tipping(items, n_perm=199, seed=1)
    u = tp.set_index("unit").loc["U"]
    assert u["r_zero"] > 1 and (np.isnan(u["r_not_significant"]) or 1 < u["r_not_significant"] <= u["r_zero"] + 0.01)


def test_topic_agreement_compares_random_and_selected_passages():
    rows = []
    rng = np.random.default_rng(0)
    for o in range(8):
        group = UNRELIABLE if o < 3 else RELIABLE
        for a in range(15):
            unit = "ECON" if rng.random() < (0.2 if group == UNRELIABLE else 0.5) else "POL"
            for sel, u in ((S.SELECTED, unit), (S.RANDOM, unit if rng.random() < 0.8 else "POL")):
                rows.append({"article_id": f"a{o}-{a}", "outlet": f"o{o}", "group": group, "selection": sel,
                             "unit": u, "passage_id": f"p{o}-{a}-{sel}"})  # fmt: skip
    t = topic_agreement(pd.DataFrame(rows), ("ECON", "POL"), min_articles=10, n_perm=199, seed=1)
    allrow = t[t["unit"] == "ALL"].iloc[0]
    assert 0.5 < allrow["agreement"] <= 1 and allrow["articles"] == 120
    econ = t[t["unit"] == "ECON"].iloc[0]
    assert econ["diff_selected"] < 0 and -1 <= econ["outlet_corr"] <= 1


def test_typical_selection_effect_is_the_difference_of_mean_outlet_gaps():
    rng = np.random.default_rng(3)
    groups = [RELIABLE] * 6 + [UNRELIABLE] * 5
    gaps = pd.DataFrame(
        {
            "outlet": [f"o{i:02d}" for i in range(11)],
            "group": groups,
            "k_selected": rng.integers(20, 60, 11),
            "n_selected": 100,
            "k_random": rng.integers(20, 60, 11),
            "n_random": 100,
        }
    )
    gaps["gap"] = gaps["k_selected"] / 100 - gaps["k_random"] / 100
    t = typical_test(gaps, 1000, 13)
    m = gaps.groupby("group")["gap"].mean()
    assert t["typical"] == pytest.approx(m[UNRELIABLE] - m[RELIABLE]) and 0 < t["p_typical"] <= 1
    one = gaps[gaps["group"] == RELIABLE]
    assert np.isnan(typical_test(one, 1000, 13)["typical"])
    f = one.rename(columns={"k_random": "k", "n_random": "n"})
    assert np.isnan(group_tests(f, 10, 1000, 100, 13)["diff"])
