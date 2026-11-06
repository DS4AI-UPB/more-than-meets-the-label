"""Data-driven topics of the articles: a BERTopic-style model, LDA and NMF, behind one interface."""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import NMF, PCA, LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

from rona_outlets.config import BertopicSettings
from rona_outlets.embeddings.encoders import l2
from rona_outlets.text.stopwords import content_tokens
from rona_outlets.themes import quality as Q

log = logging.getLogger("rona_outlets")
MAX_WORDS = 1000


def analyzer(doc: str) -> list[str]:
    return content_tokens(doc)[:MAX_WORDS]


def vectorizer(vocabulary: int) -> CountVectorizer:
    return CountVectorizer(analyzer=analyzer, max_features=vocabulary, min_df=5, max_df=0.5)


@dataclass
class TopicFit:
    """A fitted model: enough to assign new articles and to label the topics."""

    system: str
    topics: list[int]
    words: list[list[str]]
    vectorizer: CountVectorizer
    model: object = None
    tfidf: TfidfTransformer | None = None
    centroids: np.ndarray | None = None
    outlier_floor: float = -1.0
    info: dict = field(default_factory=dict)

    def assign(self, texts: list[str] | None = None, vectors: np.ndarray | None = None):
        """(dominant topic, its weight, the distribution or None) for new articles."""
        if self.system == "bertopic":
            sim = vectors @ self.centroids.T
            best = sim.argmax(axis=1)
            conf = sim[np.arange(len(sim)), best]
            labels = np.asarray(self.topics)[best]
            labels = np.where(conf < self.outlier_floor, -1, labels)
            return labels, conf, None
        counts = self.vectorizer.transform(texts)
        if self.system == "lda":
            dist = self.model.transform(counts)
        else:
            w = self.model.transform(self.tfidf.transform(counts))
            dist = w / np.where(w.sum(axis=1, keepdims=True) == 0, 1, w.sum(axis=1, keepdims=True))
        best = dist.argmax(axis=1)
        return np.asarray(self.topics)[best], dist[np.arange(len(dist)), best], dist


def fit_lda(texts: list[str], k: int, vocabulary: int, seed: int, top: int) -> TopicFit:
    vec = vectorizer(vocabulary)
    counts = vec.fit_transform(texts)
    lda = LatentDirichletAllocation(
        n_components=k, learning_method="online", batch_size=2048, max_iter=10, random_state=seed, n_jobs=1
    ).fit(counts)
    words = Q.top_words(lda.components_, vec.get_feature_names_out(), top)
    return TopicFit("lda", list(range(k)), words, vec, model=lda, info={"perplexity": float(lda.perplexity(counts))})


def fit_nmf(texts: list[str], k: int, vocabulary: int, seed: int, top: int) -> TopicFit:
    vec = vectorizer(vocabulary)
    counts = vec.fit_transform(texts)
    tfidf = TfidfTransformer(sublinear_tf=True).fit(counts)
    nmf = NMF(n_components=k, init="nndsvda", max_iter=400, random_state=seed).fit(tfidf.transform(counts))
    words = Q.top_words(nmf.components_, vec.get_feature_names_out(), top)
    return TopicFit(
        "nmf",
        list(range(k)),
        words,
        vec,
        model=nmf,
        tfidf=tfidf,
        info={"reconstruction_error": nmf.reconstruction_err_},
    )


def _reduce(x: np.ndarray, cfg: BertopicSettings, seed: int) -> tuple[np.ndarray, str]:
    if cfg.reduce == "umap":
        try:
            import umap

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                reducer = umap.UMAP(
                    n_neighbors=cfg.neighbors,
                    n_components=cfg.components,
                    metric="cosine",
                    min_dist=0.0,
                    random_state=seed,
                )
                return reducer.fit_transform(x), "umap"
        except ImportError:
            log.warning("umap-learn is not installed: PCA instead (pip install -e '.[gpu]' for UMAP)")
    n = max(2, min(10, x.shape[1] - 1, x.shape[0] - 1))
    return PCA(n_components=n, random_state=seed).fit_transform(x), "pca"


def fit_bertopic(
    texts: list[str], vectors: np.ndarray, cfg: BertopicSettings, vocabulary: int, seed: int, top: int
) -> TopicFit:
    z, reducer = _reduce(vectors, cfg, seed)
    min_size = max(5, min(cfg.min_cluster_size, len(vectors) // 20))
    clusters = HDBSCAN(min_cluster_size=min_size, copy=True).fit_predict(z)
    found = sorted(set(clusters) - {-1})
    info = {"reducer": reducer, "hdbscan_topics": len(found), "hdbscan_outliers": float((clusters == -1).mean())}
    if len(found) < 2:
        k = cfg.topics or 10
        clusters = KMeans(k, n_init=10, random_state=seed).fit_predict(z)
        found, info["fallback"] = list(range(k)), "kmeans"
    centroids = l2(np.vstack([vectors[clusters == t].mean(axis=0) for t in found]))
    sizes = np.array([(clusters == t).sum() for t in found], dtype=float)
    if cfg.topics and len(found) > cfg.topics:
        merge = AgglomerativeClustering(n_clusters=cfg.topics, metric="cosine", linkage="average").fit_predict(
            centroids
        )
        centroids = l2(np.vstack([(centroids[merge == m] * sizes[merge == m, None]).sum(0) for m in range(cfg.topics)]))
    topics = list(range(len(centroids)))
    sim = vectors @ centroids.T
    labels = sim.argmax(axis=1)
    conf = sim[np.arange(len(sim)), labels]
    floor = (
        float(np.quantile(conf[clusters != -1], 0.05)) if cfg.outliers == "keep" and (clusters != -1).any() else -1.0
    )
    vec = vectorizer(vocabulary)
    counts = vec.fit_transform(texts)
    words = Q.top_words(Q.c_tf_idf(counts, labels, topics), vec.get_feature_names_out(), top)
    info["min_cluster_size"] = min_size
    return TopicFit("bertopic", topics, words, vec, centroids=centroids, outlier_floor=floor, info=info)


def fit(system: str, texts: list[str], vectors: np.ndarray | None, settings, seed: int) -> TopicFit:
    t = settings.themes
    if system == "lda":
        return fit_lda(texts, t.lda.topics, t.vocabulary, seed, t.top_words)
    if system == "nmf":
        return fit_nmf(texts, t.nmf.topics, t.vocabulary, seed, t.top_words)
    if system == "bertopic":
        if vectors is None:
            raise ValueError("bertopic needs article embeddings: run `rona-outlets embed articles` first")
        return fit_bertopic(texts, vectors, t.bertopic, t.vocabulary, seed, t.top_words)
    raise ValueError(system)


def coherence(fit: TopicFit, texts: list[str]) -> list[float]:
    binary = fit.vectorizer.transform(texts)
    binary = sparse.csr_matrix((binary > 0).astype(np.int8))
    index = {w: i for i, w in enumerate(fit.vectorizer.get_feature_names_out())}
    return [Q.npmi(w, binary, index) for w in fit.words]


def describe(fit: TopicFit, labels: np.ndarray, coh: list[float]) -> pd.DataFrame:
    return Q.topic_table(labels, fit.words, fit.topics, coh)
