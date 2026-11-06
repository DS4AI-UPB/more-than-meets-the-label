"""Design checks of the two differences that survive all 70 primary tests (heat waves, exclamation marks).

Writes results/calibration/survivors.csv. Run from the repository root:
    python scripts/check_survivors.py [--results results] [--sims 2000] [--tcal 200000]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import outletwise as ow
from outletwise.calibration import group_dispersion, simulate

HEAT_TOPIC = "25"  # BERTopic topic: căldură, persoane, autoritățile, aproximativ


def welch(x, b):
    xb, xa = x[b], x[~b]
    return (xb.mean() - xa.mean()) / np.sqrt(xb.var(ddof=1) / len(xb) + xa.var(ddof=1) / len(xa))


def heat_rows(res: Path, sims: int, tcal: int) -> list[dict]:
    s = pd.read_csv(res / "themes/bertopic_outlet_shares.csv")
    a = pd.read_csv(res / "composition/outlets_annotated.csv")
    d = s[["group", "outlet", HEAT_TOPIC]].merge(a[["outlet", "annotated"]], on="outlet")
    d["n"] = d["annotated"]
    d["k"] = np.rint(d[HEAT_TOPIC] * d["n"]).astype(int)
    c = ow.OutletCounts.from_frame(d, group_b="unreliable")
    ex = ow.exact_studentized_p(c.k, c.n, c.is_b, statistic="mean")
    tests = ow.candidate_tests(999, 999, names=("studentized_mean",))
    rows = []
    for design, kw in [("main", {}), ("variance", {"hold": "variance"}), ("at established mean", {"null_mean": "a"}),
                       ("at listed mean", {"null_mean": "b"}), ("listed variance doubled", {"scale_b": 2.0})]:
        r = ow.rejection_rates(c, tests, sims=sims, tail_alphas=(0.005,), **kw)
        rows.append(dict(comparison="heat waves (bertopic 25)", design=design, size_05=r["size_studentized_mean"],
                         size_005=r["size_studentized_mean_0.005"], p_exact=ex["p"], t_obs=ex["t"]))
    disp = group_dispersion(c)
    mu = disp["mean_all"]
    rng = np.random.default_rng(7)
    t_obs = welch(c.k / c.n, c.is_b)
    hit = sum(abs(welch(simulate(c, mu, mu, disp, rng).k / c.n, c.is_b)) >= abs(t_obs) - 1e-12 for _ in range(tcal))
    rows[0]["p_cal"] = (hit + 1) / (tcal + 1)
    return rows


def exclamation_rows(res: Path, sims: int, tcal: int) -> list[dict]:
    m = pd.read_csv(res / "style/outlet_means.csv")
    m = m[m["in_sample"]].sort_values("outlet")
    x = m["exclam_per_1k"].to_numpy(float)
    b = (m["group"] == "unreliable").to_numpy()
    obs = ow.studentized_permutation_values(x, b, n_perm=999, seed=1, exact=True)
    t_obs, mu = welch(x, b), x.mean()
    va, vb, ma, mb = x[~b].var(ddof=1), x[b].var(ddof=1), x[~b].mean(), x[b].mean()
    ra = (x[~b] - ma) * np.sqrt((~b).sum() / ((~b).sum() - 1))
    rb = (x[b] - mb) * np.sqrt(b.sum() / (b.sum() - 1))
    rng = np.random.default_rng(5)

    def ln(mean, var, size):
        s2 = np.log(1 + var / mean**2)
        return rng.lognormal(np.log(mean) - s2 / 2, np.sqrt(s2), size)

    def gam(mean, var, size):
        return rng.gamma(mean**2 / var, var / mean, size)

    def resample(mean, r, size):
        return mean + rng.choice(r, size)

    designs = {
        "log-normal, coefficient of variation held": (ln, va * (mu / ma) ** 2, vb * (mu / mb) ** 2),
        "log-normal, variance held": (ln, va, vb),
        "gamma, variance held": (gam, va, vb),
        "centered outlet means resampled": (resample, ra, rb),
    }
    rows = []
    for design, (f, pa, pb) in designs.items():
        def draw():
            y = np.empty_like(x)
            y[~b], y[b] = f(mu, pa, (~b).sum()), f(mu, pb, b.sum())
            return y
        p = np.array([ow.studentized_permutation_values(draw(), b, n_perm=999, seed=i)["p"] for i in range(sims)])
        T = np.array([abs(welch(draw(), b)) for _ in range(tcal)])
        rows.append(dict(comparison="exclamation marks per 1,000 words", design=design, size_05=float(np.mean(p < 0.05)),
                         size_005=float(np.mean(p < 0.005)), p_exact=obs["p"], t_obs=float(t_obs),
                         p_cal=float((np.sum(T >= abs(t_obs) - 1e-12) + 1) / (tcal + 1)),
                         cv_established=float(np.sqrt(va) / ma), cv_listed=float(np.sqrt(vb) / mb), variance_ratio=float(vb / va)))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--tcal", type=int, default=200_000)
    a = ap.parse_args()
    res = Path(a.results)
    out = pd.DataFrame(heat_rows(res, a.sims, a.tcal) + exclamation_rows(res, a.sims, a.tcal))
    (res / "calibration").mkdir(exist_ok=True)
    out.to_csv(res / "calibration/survivors.csv", index=False)
    print(out.to_string())


if __name__ == "__main__":
    main()
