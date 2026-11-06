"""RQ2, vocabulary: distinctive words of the groups and of each outlet, and how alike the outlets write."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from rona_outlets.analyses.base import Context
from rona_outlets.outlets import RELIABLE, UNRELIABLE
from rona_outlets.stats.lexical import js_distance_matrix, log_odds_z, nearest_neighbours, neighbour_assortativity
from rona_outlets.text.normalize import TOKEN_RE, normalize_romanian
from rona_outlets.utils.sampling import cap_per_outlet

NAME = "vocabulary"


def outlet_word_counts(df: pd.DataFrame) -> tuple[dict[str, Counter], dict[str, str]]:
    counts, groups = {}, {}
    for outlet, g in df.groupby("outlet"):
        c = Counter()
        for text in normalize_romanian(g["text"]).str.lower():
            c.update(TOKEN_RE.findall(text))
        counts[outlet], groups[outlet] = c, g["group"].iloc[0]
    return counts, groups


def distinctive_terms(df: pd.DataFrame, min_outlets: int) -> pd.DataFrame:
    """z > 0: more typical of unreliable outlets; outlets = how many outlets use the word."""
    counts = {UNRELIABLE: Counter(), RELIABLE: Counter()}
    outlets_per_word = defaultdict(set)
    for group, outlet, text in zip(df["group"], df["outlet"], normalize_romanian(df["text"]).str.lower()):
        toks = TOKEN_RE.findall(text)
        counts[group].update(toks)
        for tok in set(toks):
            outlets_per_word[tok].add(outlet)
    vocab = [w for w, s in outlets_per_word.items() if len(s) >= min_outlets]
    yu = np.array([counts[UNRELIABLE][w] for w in vocab], dtype=float)
    yr = np.array([counts[RELIABLE][w] for w in vocab], dtype=float)
    return (
        pd.DataFrame(
            {
                "term": vocab,
                "z": log_odds_z(yu, yr),
                "count_unreliable": yu.astype(int),
                "count_reliable": yr.astype(int),
                "outlets": [len(outlets_per_word[w]) for w in vocab],
            }
        )
        .sort_values("z", ascending=False)
        .reset_index(drop=True)
    )


def distinctive_terms_balanced(df: pd.DataFrame, min_outlets: int) -> pd.DataFrame:
    """Distinctive words with every outlet weighing the same."""
    rel, occurs, totals = {}, defaultdict(lambda: {UNRELIABLE: 0, RELIABLE: 0}), {UNRELIABLE: 0, RELIABLE: 0}
    counts, group_of = outlet_word_counts(df)
    for outlet, c in counts.items():
        n = sum(c.values()) or 1
        rel[outlet] = {w: v / n for w, v in c.items()}
        group = group_of[outlet]
        totals[group] += n
        for w in c:
            occurs[w][group] += 1
    vocab = [w for w, o in occurs.items() if o[UNRELIABLE] + o[RELIABLE] >= min_outlets]
    prof = {}
    for group in (UNRELIABLE, RELIABLE):
        members = [o for o, gr in group_of.items() if gr == group]
        prof[group] = np.array([np.mean([rel[o].get(w, 0.0) for o in members]) for w in vocab]) * totals[group]
    return (
        pd.DataFrame(
            {
                "term": vocab,
                "z": log_odds_z(prof[UNRELIABLE], prof[RELIABLE]),
                "outlets_unreliable": [occurs[w][UNRELIABLE] for w in vocab],
                "outlets_reliable": [occurs[w][RELIABLE] for w in vocab],
            }
        )
        .sort_values("z", ascending=False)
        .reset_index(drop=True)
    )


def signature_terms(counts: dict[str, Counter], groups: dict[str, str], top: int, min_count: int) -> pd.DataFrame:
    total = Counter()
    for c in counts.values():
        total.update(c)
    vocab = [w for w, n in total.items() if n >= min_count]
    tot = np.array([total[w] for w in vocab], dtype=float)
    rows = []
    for outlet, c in sorted(counts.items()):
        ya = np.array([c[w] for w in vocab], dtype=float)
        z = log_odds_z(ya, tot - ya)
        best = np.argsort(z)[::-1][:top]
        rows.append({"group": groups[outlet], "outlet": outlet, "signature_words": ", ".join(vocab[i] for i in best)})
    return pd.DataFrame(rows).sort_values(["group", "outlet"]).reset_index(drop=True)


def similarity(counts: dict[str, Counter], groups: dict[str, str], vocab_size: int):
    total = Counter()
    for c in counts.values():
        total.update(c)
    vocab = [w for w, _ in total.most_common(vocab_size)]
    outlets = sorted(counts)
    m = np.array([[counts[o][w] for w in vocab] for o in outlets], dtype=float)
    dist = js_distance_matrix(m)
    link = linkage(squareform(dist, checks=False), method="average")
    return outlets, dist, link, leaves_list(link)


def matched_counts(
    counts: dict[str, Counter], articles: pd.Series, min_articles: int, tokens: int, seed: int
) -> dict[str, Counter]:
    rng = np.random.default_rng(seed)
    out = {}
    for outlet in sorted(counts):
        c = counts[outlet]
        if articles.get(outlet, 0) < min_articles or (tokens and sum(c.values()) < tokens):
            continue
        if tokens:
            words = sorted(c)
            drawn = rng.multivariate_hypergeometric(np.array([c[w] for w in words], dtype=np.int64), tokens)
            c = Counter({w: int(n) for w, n in zip(words, drawn) if n})
        out[outlet] = c
    return out


def assortativity(nn: pd.DataFrame, outlets: list[str], groups: dict[str, str], n_perm: int, seed: int) -> pd.DataFrame:
    order_ = sorted(outlets, key=lambda o: (groups[o] != UNRELIABLE, o))
    first = nn[nn["rank"] == 1].set_index("outlet").loc[order_]
    idx = {o: i for i, o in enumerate(order_)}
    is_b = np.array([groups[o] == UNRELIABLE for o in order_])
    a = neighbour_assortativity(np.array([idx[x] for x in first["neighbour"]]), is_b, n_perm, seed)
    return pd.DataFrame(
        [
            {"neighbours_of": f"{UNRELIABLE} outlets", **a["b"]},
            {"neighbours_of": f"{RELIABLE} outlets", **a["a"]},
            {"neighbours_of": "all outlets", **a["all"]},
        ]
    )


def neighbours_table(outlets, dist, groups, k: int = 3) -> pd.DataFrame:
    nn = nearest_neighbours(dist, k)
    rows = []
    for i, o in enumerate(outlets):
        for rank, j in enumerate(nn[i], 1):
            rows.append(
                {
                    "outlet": o,
                    "group": groups[o],
                    "rank": rank,
                    "neighbour": outlets[j],
                    "neighbour_group": groups[outlets[j]],
                    "js_distance": float(dist[i, j]),
                }
            )
    return pd.DataFrame(rows)


def run(ctx: Context) -> dict:
    s, store = ctx.settings.vocabulary, ctx.store
    df = cap_per_outlet(ctx.data.articles(), ctx.settings.style.per_outlet, ctx.seed)
    if df["group"].nunique() < 2:
        return {"skipped": "needs both groups"}
    store.write(NAME, "distinctive_terms", distinctive_terms(df, s.min_outlets))
    store.write(NAME, "distinctive_terms_balanced", distinctive_terms_balanced(df, s.min_outlets))
    counts, groups = outlet_word_counts(df)
    store.write(NAME, "signature_terms", signature_terms(counts, groups, s.signature_top, s.signature_min_count))
    outlets, dist, link, order = similarity(counts, groups, s.similarity_vocabulary)
    store.write(NAME, "js_distance", pd.DataFrame(dist, index=outlets, columns=outlets).reset_index(names="outlet"))
    store.write(NAME, "linkage", pd.DataFrame(link, columns=["left", "right", "distance", "size"]))
    store.write(
        NAME, "leaf_order", pd.DataFrame({"position": range(len(order)), "outlet": [outlets[i] for i in order]})
    )
    nn = neighbours_table(outlets, dist, groups)
    store.write(NAME, "neighbours", nn)
    a = assortativity(nn, outlets, groups, s.neighbour_permutations, ctx.seed)
    store.write(NAME, "assortativity", a)
    if s.matched_min_articles or s.matched_tokens:
        mc = matched_counts(counts, df["outlet"].value_counts(), s.matched_min_articles, s.matched_tokens, ctx.seed)
        if len(mc) >= 4 and len({groups[o] for o in mc}) == 2:
            mo, md, _, _ = similarity(mc, groups, s.similarity_vocabulary)
            mnn = neighbours_table(mo, md, groups)
            store.write(NAME, "neighbours_matched", mnn)
            store.write(
                NAME,
                "assortativity_matched",
                assortativity(mnn, mo, groups, s.neighbour_permutations, ctx.seed).assign(
                    min_articles=s.matched_min_articles, tokens=s.matched_tokens
                ),
            )
    p = a.set_index("neighbours_of")["p"]
    return {
        "outlets": len(outlets),
        "same_group_neighbour_p_reliable": round(float(p[f"{RELIABLE} outlets"]), 3),
        "same_group_neighbour_p_unreliable": round(float(p[f"{UNRELIABLE} outlets"]), 3),
    }
