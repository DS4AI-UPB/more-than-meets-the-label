"""Permutations of group labels across units and their p values."""

from __future__ import annotations

import numpy as np


def label_permutations(n_perm: int, m: int, nb: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    order = np.argsort(rng.random((int(n_perm), m)), axis=1)
    P = np.zeros((int(n_perm), m), dtype=bool)
    np.put_along_axis(P, order[:, :nb], True, axis=1)
    return P


def permutation_p(null: np.ndarray, obs: float, greater: bool = False, tol: float = 1e-12) -> float:
    null = np.asarray(null, float)
    null = null[~np.isnan(null)]
    hits = np.sum(null >= obs - tol) if greater else np.sum(np.abs(null) >= abs(obs) - tol)
    return float((1 + hits) / (1 + len(null)))
