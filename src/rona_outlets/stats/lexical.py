"""Word-frequency statistics: distinctive words and similarity of word distributions."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import jensenshannon

from rona_outlets.utils.permutation import permutation_p


def log_odds_z(y1, y2, prior_scale: float = 0.01, prior_floor: float = 0.01) -> np.ndarray:
    y1, y2 = np.asarray(y1, float), np.asarray(y2, float)
    prior = prior_scale * (y1 + y2) + prior_floor
    n1, n2, a0 = y1.sum(), y2.sum(), prior.sum()
    delta = np.log((y1 + prior) / (n1 + a0 - y1 - prior)) - np.log((y2 + prior) / (n2 + a0 - y2 - prior))
    return delta / np.sqrt(1 / (y1 + prior) + 1 / (y2 + prior))


def js_distance_matrix(counts: np.ndarray, smoothing: float = 1e-9) -> np.ndarray:
    m = np.asarray(counts, float) + smoothing
    m = m / m.sum(axis=1, keepdims=True)
    n = len(m)
    dist = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            dist[i, j] = dist[j, i] = jensenshannon(m[i], m[j], base=2)
    return dist


def nearest_neighbours(dist: np.ndarray, k: int = 3) -> np.ndarray:
    out = []
    for i in range(len(dist)):
        out.append([j for j in np.argsort(dist[i]) if j != i][:k])
    return np.array(out, dtype=int)


def neighbour_assortativity(nearest: np.ndarray, is_b: np.ndarray, n_perm: int, seed: int) -> dict:
    nn, lab = np.asarray(nearest, int), np.asarray(is_b, bool)

    def counts(lbl):
        same = lbl[nn] == lbl
        return same[lbl].sum(), same[~lbl].sum(), same.sum()

    obs = counts(lab)
    rng = np.random.default_rng(seed)
    perm = np.array([counts(rng.permutation(lab)) for _ in range(int(n_perm))])
    p = [permutation_p(perm[:, j], obs[j], greater=True, tol=0.0) for j in range(3)]
    exp = perm.mean(0)
    sizes = (int(lab.sum()), int((~lab).sum()), len(lab))
    return {
        key: {"observed": int(obs[j]), "outlets": sizes[j], "expected": float(exp[j]), "p": float(p[j])}
        for j, key in enumerate(("b", "a", "all"))
    }
