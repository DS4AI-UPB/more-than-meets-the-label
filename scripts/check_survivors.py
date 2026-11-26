"""Design checks of the differences that survive all 70 primary tests (BERTopic topics, exclamation marks).

Writes results/calibration/survivors.csv. Run from the repository root:
    python scripts/check_survivors.py [--results results] [--sims 2000] [--tcal 200000] [--bootstrap 9999]
    python scripts/check_survivors.py --topics 22 13 28 --labels "air travel" "artificial intelligence" "heat waves"

Without --topics the BERTopic topic is the heat-wave topic 25 of the original fit (the old behaviour).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import outletwise as ow
from outletwise.betabinomial import betabinomial_bootstrap_test
from outletwise.calibration import group_dispersion, simulate

HEAT_TOPIC = "25"  # BERTopic topic: căldură, persoane, autoritățile, aproximativ (default; --heat-topic after a refit)


def welch(x, b):
    xb, xa = x[b], x[~b]
    return (xb.mean() - xa.mean()) / np.sqrt(xb.var(ddof=1) / len(xb) + xa.var(ddof=1) / len(xa))


def topic_rows(res: Path, sims: int, tcal: int, topic: str = HEAT_TOPIC, label: str = "heat waves",
               reps: int = 9999) -> list[dict]:
    s = pd.read_csv(res / "themes/bertopic_outlet_shares.csv")
    a = pd.read_csv(res / "composition/outlets_annotated.csv")
    d = s[["group", "outlet", topic]].merge(a[["outlet", "annotated"]], on="outlet")
    d["n"] = d["annotated"]
    d["k"] = np.rint(d[topic] * d["n"]).astype(int)
    c = ow.OutletCounts.from_frame(d, group_b="unreliable")
    ex = ow.exact_studentized_p(c.k, c.n, c.is_b, statistic="mean")
    tests = ow.candidate_tests(999, 999, names=("studentized_mean",))
    rows = []
    for design, kw in [("main", {}), ("variance", {"hold": "variance"}), ("at established mean", {"null_mean": "a"}),
                       ("at listed mean", {"null_mean": "b"}), ("listed variance doubled", {"scale_b": 2.0})]:
        r = ow.rejection_rates(c, tests, sims=sims, tail_alphas=(0.005,), **kw)
        rows.append(dict(comparison=f"{label} (bertopic {topic})", design=design, size_05=r["size_studentized_mean"],
                         size_005=r["size_studentized_mean_0.005"], p_exact=ex["p"], t_obs=ex["t"]))
    disp = group_dispersion(c)
    mu = disp["mean_all"]
    rng = np.random.default_rng(7)  # the same seed for every topic
    t_obs = welch(c.k / c.n, c.is_b)
    hit = sum(abs(welch(simulate(c, mu, mu, disp, rng).k / c.n, c.is_b)) >= abs(t_obs) - 1e-12 for _ in range(tcal))
    rows[0]["p_cal"] = (hit + 1) / (tcal + 1)
    rows[0]["p_betabinomial"] = betabinomial_bootstrap_test(c, reps=reps, seed=13)["p_boot"]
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
    ap.add_argument("--bootstrap", type=int, default=9999, help="draws of the beta-binomial parametric bootstrap")
    ap.add_argument("--heat-topic", help="BERTopic topic id of the heat-wave topic (= --topics N, labelled heat waves)")
    ap.add_argument("--topics", nargs="+", help=f"BERTopic topic ids to check (default: {HEAT_TOPIC}, heat waves)")
    ap.add_argument("--labels", nargs="+", help="a label per topic (default: heat waves for the heat-wave topic, "
                                                "else topic <id>)")
    a = ap.parse_args()
    if a.heat_topic and a.topics:
        ap.error("give --topics or --heat-topic, not both")
    heat = str(a.heat_topic or HEAT_TOPIC)
    topics = [str(t) for t in (a.topics or [heat])]
    if a.labels and len(a.labels) != len(topics):
        ap.error("--labels needs one label per topic")
    labels = a.labels or ["heat waves" if t == heat else f"topic {t}" for t in topics]
    res = Path(a.results)
    rows = [r for t, lab in zip(topics, labels) for r in topic_rows(res, a.sims, a.tcal, t, lab, a.bootstrap)]
    out = pd.DataFrame(rows + exclamation_rows(res, a.sims, a.tcal))
    (res / "calibration").mkdir(exist_ok=True)
    out.to_csv(res / "calibration/survivors.csv", index=False)
    print(out.to_string())


if __name__ == "__main__":
    main()
