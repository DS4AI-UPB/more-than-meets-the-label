"""The methods added for the full-corpus design: multivariate tests, the mixed model, the inverted permutation
interval, topic quality, fractional shares, title masking, exclamation contexts, and the folds
shared by the probe and the other classifiers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from outletwise import multivariate as MV
from outletwise.glmm import binomial_glmm
from outletwise.outlet_level import OutletCounts, shift_interval
from scipy import sparse
from sklearn.model_selection import StratifiedGroupKFold

from rona_outlets.analyses import classification as C
from rona_outlets.analyses import units as U
from rona_outlets.analyses.style import exclamation_contexts
from rona_outlets.config import ClassificationSettings
from rona_outlets.text.masking import strip_outlet_from_titles
from rona_outlets.text.normalize import target_key
from rona_outlets.themes import quality as Q


def _two_clouds(shift: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    is_b = np.r_[np.zeros(12, bool), np.ones(9, bool)]
    x = rng.normal(size=(21, 5))
    x[is_b, 0] += shift
    D = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
    return D, is_b


def test_permanova_and_clustering_find_planted_groups_only():
    D, is_b = _two_clouds(4.0)
    sep = MV.permanova(D, is_b, 999, 1)
    assert sep["p_permanova"] < 0.01 and sep["r2"] > 0.4
    agree = MV.agreement(MV.clusterings(D, 2)["average"], is_b, 999, 1)
    assert agree["ari"] > 0.8 and agree["p_ari"] < 0.01
    D0, is_b0 = _two_clouds(0.0, seed=3)
    assert MV.permanova(D0, is_b0, 999, 1)["p_permanova"] > 0.05
    assert MV.mantel(D, D, 199, 1)["mantel_r"] == pytest.approx(1.0)
    assert MV.mds(D).shape == (21, 2)


def test_permdisp_sees_a_more_heterogeneous_group():
    rng = np.random.default_rng(5)
    is_b = np.r_[np.zeros(12, bool), np.ones(12, bool)]
    x = rng.normal(size=(24, 3)) * np.where(is_b, 3.0, 0.5)[:, None]
    D = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
    r = MV.permdisp(D, is_b, 999, 1)
    assert r["dispersion_b"] > r["dispersion_a"] and r["p_permdisp"] < 0.01


def test_glmm_recovers_the_group_effect():
    rng = np.random.default_rng(11)
    is_b = np.r_[np.zeros(20, bool), np.ones(13, bool)]
    u = rng.normal(0, 0.4, 33)
    eta = -1.0 + 0.8 * is_b + u
    n = rng.integers(500, 5000, 33)
    k = rng.binomial(n, 1 / (1 + np.exp(-eta)))
    r = binomial_glmm(k, n, is_b)
    realized = eta[is_b].mean() - eta[~is_b].mean()  # the effect in this draw of the outlets
    assert abs(r["log_odds_ratio"] - realized) < 0.1 and r["ci_low"] < np.exp(realized) < r["ci_high"]
    assert 0.2 < r["sigma"] < 0.7 and r["p_lrt"] < 0.05


def test_shift_interval_contains_the_estimate_and_is_wider_with_noise():
    rng = np.random.default_rng(2)
    is_b = np.r_[np.zeros(10, bool), np.ones(8, bool)]
    n = np.full(18, 400)
    k = rng.binomial(n, np.where(is_b, 0.3, 0.2) + rng.normal(0, 0.03, 18).clip(-0.15, 0.15))
    c = OutletCounts.from_arrays(k, n, is_b)
    lo, hi = shift_interval(c, 999, 1)
    assert lo < c.mean_difference() < hi and lo > 0
    k2 = rng.binomial(n, np.where(is_b, 0.3, 0.2) + rng.normal(0, 0.1, 18).clip(-0.15, 0.15))
    lo2, hi2 = shift_interval(OutletCounts.from_arrays(k2, n, is_b), 999, 1)
    assert hi2 - lo2 > hi - lo


def test_topic_quality_measures():
    counts = sparse.csr_matrix(np.array([[3, 0, 1], [2, 0, 0], [0, 4, 1], [0, 3, 0]]))
    w = Q.c_tf_idf(counts, np.array([0, 0, 1, 1]), [0, 1])
    assert w[0, 0] > w[0, 1] and w[1, 1] > w[1, 0]
    binary = (counts > 0).astype(int)
    index = {"a": 0, "b": 1, "c": 2}
    assert Q.npmi(["a", "b"], binary, index) == -1.0  # never together
    assert Q.npmi(["a", "c"], binary, index) == pytest.approx(0.0, abs=1e-9)  # together as often as by chance
    assert Q.diversity([["a", "b"], ["a", "c"]]) == 0.75
    assert Q.stability([np.array([0, 0, 1, 1]), np.array([1, 1, 0, 0])]) == pytest.approx(1.0)


def test_fractional_shares_sum_to_one_per_article():
    m = pd.DataFrame(
        {
            "article_id": ["a", "a", "a", "b"],
            "outlet": ["o1", "o1", "o1", "o2"],
            "group": ["reliable"] * 3 + ["unreliable"],
            "unit": ["X", "X", "Y", "Y"],
        }
    )
    f = U.article_fractions(m, ("X", "Y"))
    assert f.set_index("article_id").loc["a", "X"] == pytest.approx(2 / 3)
    assert np.allclose(f[["X", "Y"]].sum(axis=1), 1)
    c = U.fraction_counts(f, "X").set_index("outlet")
    assert c.loc["o1", "k"] == pytest.approx(2 / 3) and c.loc["o1", "n"] == 1


def test_titles_lose_the_outlet_name_but_keep_their_content():
    t = strip_outlet_from_titles(
        pd.Series(["Guvernul a decis - Digi24", "HotNews.ro: Titlu", "Potrivit G4Media, ministrul a plecat"]),
        ["digi24.ro", "hotnews.ro", "g4media.ro"],
    ).tolist()
    assert t == ["Guvernul a decis", "Titlu", "Potrivit publicația, ministrul a plecat"]
    assert target_key("Ministrul Sănătății,") == "ministrul sanatatii"


def test_exclamation_contexts():
    df = pd.DataFrame(
        {
            "outlet": ["o"],
            "group": ["unreliable"],
            "word_count": [40],
            "text": [
                "Votați acum!\nEl a spus „Nu plecăm!” și a continuat discursul în fața oamenilor adunați în piață. "
                "Cine plătește?! Nimeni nu știe!! Așa stau lucrurile în țara asta, spun oamenii!"
            ],
        }
    )
    e = exclamation_contexts(df).iloc[0]
    assert e["short_lines"] > 0 and e["in_quotes"] > 0 and e["questions"] > 0 and e["repeated"] > 0 and e["body"] > 0


def test_fold_design_matches_the_probe_folds():
    rng = np.random.default_rng(0)
    outlets = [f"r{i}" for i in range(6)] + [f"u{i}" for i in range(6)]
    df = pd.DataFrame(
        {
            "article_id": [f"x{i}" for i in range(240)],
            "outlet": np.repeat(outlets, 20),
            "group": ["reliable"] * 120 + ["unreliable"] * 120,
            "text": [" ".join(rng.choice(["alfa", "beta", "gama", "delta"], 10)) for _ in range(240)],
        }
    )
    s = ClassificationSettings(folds=5)
    d = C.fold_design(df, s, 13)
    assert d["fold_random"].between(0, 4).all() and d["fold_outlets_held_out"].between(0, 4).all()
    # outlets held out: an outlet's articles are always in one fold
    assert (d.groupby("outlet")["fold_outlets_held_out"].nunique() == 1).all()
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=13)
    _, _, test_sets = C.cross_validate(df, splitter, 1000, groups=df["outlet"])
    for i, test in enumerate(test_sets):
        assert set(d.iloc[test]["fold_outlets_held_out"]) == {i}
