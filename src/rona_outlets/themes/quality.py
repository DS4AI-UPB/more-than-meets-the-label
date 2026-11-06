"""How good are the topics? Word labels, coherence, diversity, stability."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import adjusted_rand_score


def c_tf_idf(counts: sparse.spmatrix, labels: np.ndarray, topics: list[int]) -> np.ndarray:
    rows = []
    for t in topics:
        idx = np.flatnonzero(labels == t)
        rows.append(np.asarray(counts[idx].sum(axis=0)).ravel() if len(idx) else np.zeros(counts.shape[1]))
    tf = np.vstack(rows).astype(float)
    f = tf.sum(axis=0)
    avg = tf.sum() / max(len(topics), 1)
    return tf * np.log1p(avg / np.where(f == 0, 1, f))


def top_words(weights: np.ndarray, vocabulary: np.ndarray, k: int) -> list[list[str]]:
    return [list(vocabulary[np.argsort(-w)[:k]]) for w in weights]


def npmi(words: list[str], binary: sparse.spmatrix, index: dict[str, int], eps: float = 1e-12) -> float:
    """Mean NPMI of the word pairs over documents (binary document x word matrix)."""
    cols = [index[w] for w in words if w in index]
    if len(cols) < 2:
        return float("nan")
    B = binary[:, cols].astype(bool).astype(float)
    n = B.shape[0]
    p = np.asarray(B.sum(axis=0)).ravel() / n
    joint = (B.T @ B).toarray() / n
    vals = []
    for i, j in itertools.combinations(range(len(cols)), 2):
        pij = joint[i, j]
        if pij <= 0:
            vals.append(-1.0)
            continue
        vals.append(np.log(pij / (p[i] * p[j] + eps)) / -np.log(pij + eps))
    return float(np.mean(vals))


def diversity(words: list[list[str]], k: int = 25) -> float:
    tops = [w[:k] for w in words]
    total = sum(len(w) for w in tops)
    return len({x for w in tops for x in w}) / total if total else float("nan")


def stability(assignments: list[np.ndarray]) -> float:
    pairs = list(itertools.combinations(range(len(assignments)), 2))
    if not pairs:
        return float("nan")
    return float(np.mean([adjusted_rand_score(assignments[a], assignments[b]) for a, b in pairs]))


def topic_table(labels: np.ndarray, words: list[list[str]], topics: list[int], coherence: list[float]) -> pd.DataFrame:
    sizes = pd.Series(labels).value_counts()
    n = len(labels)
    return pd.DataFrame(
        {
            "topic": topics,
            "articles": [int(sizes.get(t, 0)) for t in topics],
            "share": [sizes.get(t, 0) / n for t in topics],
            "label": [", ".join(w[:4]) for w in words],
            "words": [" ".join(w) for w in words],
            "npmi": coherence,
        }
    )
