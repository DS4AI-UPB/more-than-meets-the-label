"""The statistical building blocks, on cases with known answers."""

import numpy as np
import pytest
from outletwise import (
    OutletCounts,
    PowerDesign,
    bootstrap_interval,
    cliffs_delta,
    design_effect,
    diagnostics,
    effective_number,
    equivalence,
    holm,
    icc_binary,
    mann_whitney_shares,
    minimum_detectable_effect,
    odds_ratio,
    permutation_test,
    wild_cluster_test,
    wilson,
)
from outletwise.multiple import benjamini_hochberg
from scipy import stats

from rona_outlets.stats.lexical import js_distance_matrix, log_odds_z, nearest_neighbours, neighbour_assortativity


def counts(shares_a, shares_b, n=200, seed=0):
    rng = np.random.default_rng(seed)
    p = np.r_[shares_a, shares_b]
    nn = np.full(len(p), n)
    return OutletCounts.from_arrays(rng.binomial(nn, p), nn, np.r_[np.zeros(len(shares_a)), np.ones(len(shares_b))])


def test_holm_matches_the_definition_and_keeps_nan():
    p = np.array([0.01, 0.04, 0.03, np.nan, 0.5])
    adj = holm(p)
    assert np.isnan(adj[3])
    assert adj[0] == pytest.approx(0.04) and adj[2] == pytest.approx(0.09) and adj[1] == pytest.approx(0.09)
    assert adj[4] == pytest.approx(0.5)
    assert benjamini_hochberg([0.01, 0.02, 0.03]) == pytest.approx([0.03, 0.03, 0.03])


def test_permutation_test_detects_a_group_difference_and_not_its_absence():
    strong = counts([0.2] * 8, [0.4] * 8)
    r = permutation_test(strong, 2000, 1)
    assert r["diff"] == pytest.approx(strong.pooled_difference()) and r["p"] < 0.01
    null = counts([0.3] * 8, [0.3] * 8, seed=3)
    assert permutation_test(null, 2000, 1)["p"] > 0.05
    assert np.isnan(permutation_test(counts([0.3], [0.3] * 4), 99, 1)["p"])  # one outlet in a group


def test_permutation_p_is_bounded_by_the_number_of_permutations():
    r = permutation_test(counts([0.1] * 10, [0.9] * 10), 99, 1)
    assert r["p"] == pytest.approx(1 / 100)


def test_equal_weight_statistic_ignores_outlet_size():
    c = OutletCounts.from_arrays([10, 100, 30, 300], [100, 1000, 100, 1000], [0, 0, 1, 1])
    assert c.mean_difference() == pytest.approx(0.2)
    assert permutation_test(c, 99, 1, statistic="mean")["diff"] == pytest.approx(0.2)


def test_bootstrap_interval_contains_the_estimate_and_narrows_with_level():
    c = counts([0.2, 0.25, 0.3, 0.22, 0.28], [0.35, 0.4, 0.3, 0.45, 0.38])
    lo95, hi95 = bootstrap_interval(c, 2000, 1, 0.95)
    lo90, hi90 = bootstrap_interval(c, 2000, 1, 0.90)
    assert lo95 <= c.pooled_difference() <= hi95
    assert lo95 <= lo90 and hi90 <= hi95


def test_mann_whitney_orientation_positive_when_unreliable_higher():
    c = counts([0.1, 0.12, 0.11], [0.3, 0.32, 0.35])
    r = mann_whitney_shares(c)
    assert r["r"] == pytest.approx(1.0) and r["median_b"] > r["median_a"]
    assert cliffs_delta([3, 4, 5], [1, 2, 3]) > 0


def test_wild_cluster_bootstrap_rejects_a_large_effect_and_accepts_none():
    assert wild_cluster_test(counts([0.2] * 10, [0.45] * 10), 999, 1)["p_wild"] < 0.01
    assert wild_cluster_test(counts([0.3] * 10, [0.3] * 10, seed=4), 999, 1)["p_wild"] > 0.05


def test_icc_is_near_zero_without_clustering_and_large_with_it():
    rng = np.random.default_rng(2)
    n = np.full(30, 400)
    assert abs(icc_binary(rng.binomial(n, 0.3), n)) < 0.01
    p = rng.uniform(0.05, 0.6, 30)
    icc = icc_binary(rng.binomial(n, p), n)
    assert icc > 0.05
    assert design_effect(n, icc) == pytest.approx(1 + (400 - 1) * icc)
    d = diagnostics(OutletCounts.from_arrays(rng.binomial(n, p), n, np.arange(30) % 2 == 0))
    assert d["effective_units"] < d["units"]


def test_effect_helpers():
    assert effective_number([1, 1, 1, 1]) == pytest.approx(4)
    assert effective_number([97, 1, 1, 1]) < 1.1
    assert odds_ratio(0.5, 0.5) == pytest.approx(1) and np.isnan(odds_ratio(0.0, 0.5))
    lo, hi = wilson(30, 100)
    assert lo < 0.3 < hi
    ci = stats.binomtest(30, 100).proportion_ci(method="wilson")
    assert lo == pytest.approx(ci.low, abs=1e-4) and hi == pytest.approx(ci.high, abs=1e-4)


def test_minimum_detectable_effect_is_found_for_big_samples_and_not_for_tiny_ones():
    design = PowerDesign(reps=40, permutations=99, step=0.05, max_effect=0.3)
    big = counts([0.3] * 15, [0.3] * 15, n=400)
    r = minimum_detectable_effect(big, 0.05, "mannwhitney", design, 1)
    assert 0 < r["mde"] <= 0.15
    tiny = counts([0.1, 0.6], [0.2, 0.7], n=10)
    assert np.isinf(minimum_detectable_effect(tiny, 0.05, "permutation", design, 1)["mde"])
    logit = minimum_detectable_effect(big, 0.05, "mannwhitney", PowerDesign(reps=40, step=0.05, shift="logit"), 1)
    assert np.isfinite(logit["mde"])


def test_equivalence_needs_the_interval_inside_the_margin():
    tight = counts([0.30] * 20, [0.30] * 20, n=2000, seed=5)
    assert equivalence(tight, 0.05, 0.90, 1000, 1)["equivalent"]
    wide = counts([0.1, 0.5], [0.2, 0.6], n=20)
    e = equivalence(wide, 0.05, 0.90, 1000, 1)
    assert not e["equivalent"] and e["bound"] > 0.05


def test_lexical_statistics():
    z = log_odds_z([100, 10, 50], [10, 100, 50])
    assert z[0] > 0 > z[1] and abs(z[2]) < abs(z[0])
    d = js_distance_matrix(np.array([[10, 0, 0], [9, 1, 0], [0, 0, 10]]))
    assert d[0, 1] < d[0, 2] and np.allclose(d, d.T) and (np.diag(d) == 0).all()
    assert list(nearest_neighbours(d, 1)[:, 0]) == [1, 0, 1]
    a = neighbour_assortativity(np.array([1, 0, 3, 2]), np.array([True, True, False, False]), 999, 1)
    assert a["all"]["observed"] == 4 and a["all"]["p"] < 0.5
