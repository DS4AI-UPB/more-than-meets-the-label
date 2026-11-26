"""The beta-binomial comparator, the general simulation study, the month-adjusted shares and the recall frame."""

import numpy as np
import pandas as pd
import pytest
from outletwise import simstudy as SS
from outletwise.betabinomial import betabinomial_test, fit_group
from outletwise.outlet_level import OutletCounts

from rona_outlets.analyses.robustness import month_adjusted
from rona_outlets.analyses.validation import same_target, score_recall
from rona_outlets.outlets import RELIABLE, UNRELIABLE


def test_fit_group_recovers_mean_and_concentration():
    rng = np.random.default_rng(1)
    n = np.full(400, 300)
    p = rng.beta(0.3 * 20, 0.7 * 20, 400)
    k = rng.binomial(n, p)
    f = fit_group(k, n)
    assert f["mu"] == pytest.approx(0.3, abs=0.01)
    assert f["phi"] == pytest.approx(20, rel=0.2)
    assert f["var_mu"] > 0


def test_betabinomial_test_detects_a_difference_and_not_a_null():
    rng = np.random.default_rng(2)
    n = np.full(60, 500)
    is_b = np.r_[np.zeros(30, bool), np.ones(30, bool)]
    p = np.where(is_b, rng.beta(0.45 * 10, 0.55 * 10, 60), rng.beta(0.30 * 50, 0.70 * 50, 60))
    r = betabinomial_test(OutletCounts.from_arrays(rng.binomial(n, p), n, is_b))
    assert r["diff"] == pytest.approx(0.15, abs=0.05) and r["p"] < 0.001 and r["ci_low"] < r["diff"] < r["ci_high"]
    assert r["icc_b"] > r["icc_a"]
    p0 = np.where(is_b, rng.beta(0.3 * 10, 0.7 * 10, 60), rng.beta(0.3 * 50, 0.7 * 50, 60))
    r0 = betabinomial_test(OutletCounts.from_arrays(rng.binomial(n, p0), n, is_b))
    assert r0["p"] > 0.01


def test_betabinomial_needs_two_outlets_per_group():
    c = OutletCounts.from_arrays([5, 6, 7], [10, 10, 10], [False, False, True])
    assert np.isnan(betabinomial_test(c)["p"])


@pytest.mark.parametrize("dist", SS.DISTRIBUTIONS)
def test_marginals_have_the_requested_mean_and_variance(dist):
    z = np.random.default_rng(0).standard_normal(200_000)
    for tau2 in (0.0025, 0.04):
        p = SS.quantile(dist, 0.3, tau2, z)
        assert p.mean() == pytest.approx(0.3, abs=0.003)
        assert p.var() == pytest.approx(tau2, rel=0.03)


def test_estimands_part_only_with_informative_size_and_unequal_dispersion():
    assert not SS.Cell(21, 10, 16, 1.5, 0.0, "beta").estimands_part
    assert not SS.Cell(21, 10, 1, 1.5, 0.5, "beta").estimands_part
    cell = SS.Cell(21, 10, 16, 1.5, 0.5, "beta")
    assert cell.estimands_part
    at_typical = SS.population(cell, cell.mean)
    assert at_typical["typical"] == 0 and at_typical["pooled"] > 0.05  # larger outlets have larger shares
    mu_b = SS.pooled_null_mean(cell)
    assert mu_b < cell.mean and abs(SS.population(cell, mu_b)["pooled"]) < 1e-3


def test_draw_and_run_scenario_shapes():
    cell = SS.Cell(5, 5, 4, 1.5, 0.0, "mixture")
    c = SS.draw(cell, cell.mean, np.random.default_rng(3))
    assert len(c) == 10 and c.n_b == 5 and np.all(c.k <= c.n) and np.all(c.n >= cell.min_n)
    which = SS.tests(99, 99)
    r = SS.run_scenario(cell, "alternative", 6, 5, which, interval_sims=3, n_perm=99)
    assert set(f"reject_{t}" for t in which) <= set(r) and 0 <= r["reject_studentized_mean"] <= 1
    assert "cover_welch" in r and "bias_mean_diff" in r and r["true_typical"] > 0


def test_run_calibrated_returns_both_rates():
    cell = SS.Cell(5, 5, 4, 1.5, 0.0, "beta")
    r = SS.run_calibrated(cell, outer=3, inner=19, seed=1, n_perm=99)
    assert {"reject_studentized_mean", "reject_calibrated"} <= set(r)


def test_month_adjustment_removes_the_news_cycle():
    f = pd.DataFrame({"outlet": ["x", "y", "y"], "month": ["m2", "m1", "m2"], "k": [50, 10, 50], "n": [100, 100, 100]})
    c = OutletCounts.from_arrays([50, 60], [100, 200], [True, False], ["x", "y"])
    ((_, _, adj),) = month_adjusted([("u", "article share", c)], [("u", "article share", f)])
    assert adj.shares == pytest.approx([110 / 300, 110 / 300])


def test_same_target_matches_variants_of_a_name():
    assert same_target("Guvernul", "Guvernul României")
    assert same_target("Nicușor Dan", "Nicusor Dan")
    assert not same_target("PSD", "PNL")
    assert not same_target("Guvernul", "Guvernatorul")  # agreemint: containment as whole words


def test_agreement_measures_come_from_agreemint():
    from rona_outlets.stats import agreement as A

    a = {"i1": "x", "i2": "y", "i3": "x", "i4": "y"}
    r = A.label_agreement(a, dict(a), bootstrap=0)
    assert r["items"] == 4 and r["alpha"] == 1 and r["agreement"] == 1
    t = A.target_agreement({"p": [("Guvernul", "GUV", "negative"), ("PSD", "POL", "neutral")]},
                           {"p": [("guvernul", "GUV", "positive"), ("PNL", "POL", "neutral")]})  # fmt: skip
    assert t["matched"] == 1 and t["unlabeled_f1"] == 0.5 and t["labeled_f1"] == 0.0
    assert t["category_agreement"] == 1.0 and t["polarity_agreement"] == 0.0


def test_score_recall_counts_matches_by_group():
    found = "Guvernul | POLITICA | negative || PSD | PARTIDE | neutral"
    key = pd.DataFrame({"item_id": ["r1", "r2"], "outlet": ["a.ro", "b.ro"], "group": [RELIABLE, UNRELIABLE],
                        "model_targets": [found, ""]})  # fmt: skip
    labels = pd.DataFrame({"item_id": ["r1", "r1", "r2"], "coder": ["A", "A", "A"],
                           "target": ["Guvernul României", "Ilie Bolojan", "UE"],
                           "category_human": ["POLITICA", "POLITICA", "UE"],
                           "polarity_human": ["negative", "positive", "neutral"]})  # fmt: skip
    r = score_recall(key, labels)
    overall = r["recall"].iloc[0]
    assert overall["human_targets"] == 3 and overall["matched"] == 1 and overall["model_targets"] == 2
    assert overall["polarity_agreement"] == 1.0 and overall["category_agreement"] == 1.0
    g = r["recall_by_group"].set_index("group")
    assert g.loc[RELIABLE, "recall"] == 0.5 and g.loc[UNRELIABLE, "recall"] == 0.0


def test_relative_sensitivity_counts_targets_found_as_their_macro_category():
    from rona_outlets.analyses.validation import relative_sensitivity

    key = pd.DataFrame({"item_id": ["r1", "r2", "r3"], "outlet": ["a.ro", "b.ro", "c.ro"],
                        "group": [RELIABLE, UNRELIABLE, UNRELIABLE],
                        "model_targets": ["Guvernul | ECONOMIE | negative || BNR | ECONOMIE | neutral",
                                          "Guvernul | POLITICA | negative", ""]})  # fmt: skip
    labels = pd.DataFrame({"item_id": ["r1", "r1", "r2", "r3"], "coder": ["A"] * 4,
                           "target": ["Guvernul României", "BNR", "Guvernul", "Inflația"],
                           "category_human": ["ECONOMIE", "ECONOMIE", "ECONOMIE", "ECONOMIE"],
                           "polarity_human": ["negative", "neutral", "negative", "negative"]})  # fmt: skip
    t = relative_sensitivity(key, labels, {"ECONOMIE": "ECONOMY", "POLITICA": "POLITICS"}, reps=50).set_index("group")
    assert t.loc[RELIABLE, "targets"] == 2 and t.loc[RELIABLE, "found_as_unit"] == 1.0
    assert t.loc[UNRELIABLE, "targets"] == 2 and t.loc[UNRELIABLE, "found"] == 0.5
    assert t.loc[UNRELIABLE, "found_as_unit"] == 0.0 and t.loc[UNRELIABLE, "relative_sensitivity"] == 0.0


def test_simstudy_grid_tables_and_figure(tmp_path):
    """A tiny grid through the analysis, the four S17 tables and Figure 2."""
    from dataclasses import replace
    from types import SimpleNamespace

    from rona_outlets.analyses import simstudy as A
    from rona_outlets.analyses.base import analysis_taxonomy
    from rona_outlets.config import load_settings
    from rona_outlets.reporting.figures import Figures
    from rona_outlets.reporting.tables import Tables
    from rona_outlets.results import ResultStore

    s = load_settings()
    small = replace(s.simstudy, designs=((5, 5),), ratios=(1.0, 16.0), volume_sd=(0.0, 1.5), rho=(0.0, 0.5),
                    distributions=("beta",), sims=4, power_sims=3, interval_sims=2, glmm_sims=2,
                    glmm_designs=((5, 5),), permutations=49, wild_reps=49, calibrated_outer=2, calibrated_inner=9,
                    calibrated_designs=((5, 5),), calibrated_ratios=(16.0,), tail_designs=((5, 5),), tail_sims=3,
                    tail_permutations=49, bootstrap_outer=2, bootstrap_reps=5, workers=1)  # fmt: skip
    settings = replace(s, simstudy=small)
    store = ResultStore(tmp_path / "results")
    summary = A.run(SimpleNamespace(settings=settings, store=store, seed=settings.seed))
    assert summary["calibrated_cells"] == 1 and store.has("simstudy", "grid")
    assert summary["tail_cells"] == 6 and summary["bootstrap_cells"] == 1
    grid = store.read("simstudy", "grid")
    assert {"typical_null", "pooled_null", "alternative"} <= set(grid["scenario"]) and grid["reject_glmm"].notna().any()
    t = Tables(store, settings, analysis_taxonomy(settings))
    for name in (
        "simstudy_size",
        "simstudy_estimands",
        "simstudy_power",
        "simstudy_calibrated",
        "simstudy_tails",
        "simstudy_bootstrap",
    ):
        body = getattr(t, name)()
        assert body.count("\\\\") >= 1 and not body.startswith("%"), name
    paths = Figures(store, settings, analysis_taxonomy(settings), tmp_path / "fig").simstudy()
    assert paths[0].stat().st_size > 1000
