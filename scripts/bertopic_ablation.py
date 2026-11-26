#!/usr/bin/env python
"""BERTopic ablation: embedding model x fitting data x seed.

A robustness check of the paper's 30-topic BERTopic tests, not a search for a better model. Every variant uses the
paper's settings (--config, default config/default.toml) except the one factor varied.

Stages (run from the repository root):

  check                                  load settings, context, corpus and embeddings; print what would be used
  embed   --model KEY                    encode every article with one model (GPU); BGE-M3 is reused, not recomputed
  fit     --model KEY --data a|b [--seeds 13 1013 2013 3013 4013]
                                         fit, assign every article, run the paper's outlet-level topic test
  summary [--reference DIR]              stability, agreement between embeddings, named topics, significant topics;
                                         the reference is the paper's topic model (default <data>/themes/bertopic)

Fitting data: a = the paper's balanced sample (themes.fit_sample, at most fit_sample/outlets per outlet, drawn with
the seed, as in the paper's stability check); b = all articles (the seed then only changes UMAP and the clustering).

Reused from rona_outlets (no statistics are reimplemented here):
  embeddings.build.article_text           the text the paper embeds: title + first `article_words` words
  embeddings.encoders.SentenceTransformerEncoder
  themes.fit.balanced_sample, themes.fit._texts_of
  themes.topics.fit_bertopic, themes.topics.coherence, themes.topics.describe
  themes.quality.diversity
  analyses.themes.support, why_untested, test_units  (studentized permutation test + Holm over selected topics)

Outputs go to --out (default: <results>/ablation); embeddings to <data>/embeddings/KEY. No article text is written anywhere: only ids, topic numbers, top words and statistics.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rona_outlets.analyses import themes as AT
from rona_outlets.analyses.base import Context
from rona_outlets.config import load_settings
from rona_outlets.data import schema as S
from rona_outlets.embeddings.build import article_text
from rona_outlets.themes import fit as F
from rona_outlets.themes import quality as Q
from rona_outlets.themes import topics as TM

log = logging.getLogger("ablation")

CONFIG = "config/default.toml"
OUT = Path("ablation")
SEEDS = [13, 1013, 2013, 3013, 4013]
CHUNK = 20_000

# Each model embeds exactly the paper's text (title + first 300 words), with its own prompt and maximum length.
MODELS = {
    "bge_m3": dict(  # the paper's model: reused from `rona-outlets embed`, never recomputed
        hf="BAAI/bge-m3", prefix="", max_length=512, batch=256
    ),
    "e5_large": dict(  # MIT; documents need the "passage: " prefix; 512 tokens
        hf="intfloat/multilingual-e5-large", prefix="passage: ", max_length=512, batch=256
    ),
    "qwen3_4b": dict(  # Apache-2.0; documents take no instruction; 32k context, 1024 covers title + 300 words
        hf="Qwen/Qwen3-Embedding-4B", prefix="", max_length=1024, batch=32
    ),
    "mpnet": dict(  # Apache-2.0; no prefix; 128 tokens, so it sees only roughly the first 80-100 words
        hf="sentence-transformers/paraphrase-multilingual-mpnet-base-v2", prefix="", max_length=128, batch=256
    ),
}


def settings_and_ids():
    settings = load_settings(CONFIG)
    articles_csv = S.articles_path(settings)
    ids = pd.read_csv(articles_csv, dtype=str, keep_default_na=False, usecols=["article_id", "outlet"])
    return settings, articles_csv, ids


def emb_dir(settings, key: str) -> Path:
    name = settings.embeddings.name if key == "bge_m3" else key
    return Path(settings.path("data")) / "embeddings" / name


def load_vectors(settings, key: str, ids: pd.DataFrame) -> np.ndarray:
    d = emb_dir(settings, key)
    emb_ids = pd.read_csv(d / "articles.csv", dtype=str, keep_default_na=False)["article_id"]
    if not emb_ids.reset_index(drop=True).equals(ids["article_id"].reset_index(drop=True)):
        raise ValueError(f"{d}/articles.csv is not in the order of articles.csv")
    return np.load(d / "articles.npy").astype(np.float32)


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


# --------------------------------------------------------------------------------------------------- check


def check() -> None:
    settings, articles_csv, ids = settings_and_ids()
    t = settings.themes
    log.info("articles.csv: %s, %d rows, %d outlets", articles_csv, len(ids), ids["outlet"].nunique())
    log.info("bertopic: %s; fit_sample %d, vocabulary %d, top_words %d, seed %d",
             t.bertopic, t.fit_sample, t.vocabulary, t.top_words, settings.seed)
    log.info("outlet_tests: %s", settings.outlet_tests)
    ctx = Context.from_settings(settings)
    art = ctx.data.articles()[["article_id", "outlet"]]
    groups = ctx.registry.groups()
    g = art["outlet"].map(groups)
    log.info("analytic sample: %d articles; per group %s; unmapped %d",
             len(art), g.value_counts().to_dict(), int(g.isna().sum()))
    for key in MODELS:
        d = emb_dir(settings, key)
        if (d / "articles.npy").exists():
            x = load_vectors(settings, key, ids)
            norms = np.linalg.norm(x[:2000], axis=1)
            log.info("%s: %s, norms of first 2000 rows %.4f..%.4f", key, x.shape, norms.min(), norms.max())
        else:
            log.info("%s: not embedded yet (%s)", key, d)
    sample = F.balanced_sample(ids, t.fit_sample, settings.seed)
    log.info("balanced sample, seed %d: %d articles, at most %d per outlet",
             settings.seed, len(sample), sample["outlet"].value_counts().max())


# --------------------------------------------------------------------------------------------------- embed


def embed(key: str) -> None:
    from rona_outlets.embeddings.encoders import SentenceTransformerEncoder

    if key == "bge_m3":
        raise SystemExit("bge_m3 is reused from `rona-outlets embed`, not recomputed")
    settings, articles_csv, ids = settings_and_ids()
    m, words = MODELS[key], settings.embeddings.article_words
    d = emb_dir(settings, key)
    d.mkdir(parents=True, exist_ok=True)
    encoder = SentenceTransformerEncoder(m["hf"], m["batch"], m["max_length"], precision="auto")
    parts, done, t0 = [], 0, time.time()
    for chunk in pd.read_csv(articles_csv, dtype=str, keep_default_na=False,
                             usecols=["article_id", "title", "text"], chunksize=CHUNK):
        texts = [m["prefix"] + article_text(a, b, words) for a, b in zip(chunk["title"], chunk["text"])]
        parts.append(encoder.encode(texts).astype(np.float16))
        done += len(chunk)
        log.info("%s: embedded %d of %d articles", key, done, len(ids))
    x = np.vstack(parts)
    np.save(d / "articles.npy", x)
    ids[["article_id"]].to_csv(d / "articles.csv", index=False)
    write_json(d / "meta.json", dict(model=m["hf"], prefix=m["prefix"], max_length=m["max_length"],
                                     article_words=words, shape=list(x.shape), dtype="float16",
                                     seconds=round(time.time() - t0)))
    log.info("%s: %s vectors -> %s", key, x.shape, d)


# ----------------------------------------------------------------------------------------------------- fit


def fit_one(key, data, seed, settings, articles_csv, ids, x, ctx, all_texts):
    t = settings.themes
    name = f"{key}-{data}-{seed}"
    d = OUT / "fits" / name
    if (d / "quality.json").exists():
        log.info("%s: done already, skipped", name)
        return
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pos_of = pd.Series(np.arange(len(ids)), index=ids["article_id"])

    if data == "a":
        sample = F.balanced_sample(ids, t.fit_sample, seed)
        pos = pos_of.loc[sample["article_id"]].to_numpy()
        texts_by_id = F._texts_of(articles_csv, set(sample["article_id"]))
        texts = [texts_by_id[a] for a in sample["article_id"]]
        np.save(d / "sample_positions.npy", pos.astype(np.int32))
    else:
        pos = np.arange(len(ids))
        texts = all_texts
    model = TM.fit_bertopic(texts, x[pos], t.bertopic, t.vocabulary, seed, t.top_words)

    labels = np.concatenate([model.assign(vectors=x[s:s + CHUNK])[0] for s in range(0, len(x), CHUNK)])
    np.save(d / "labels.npy", labels.astype(np.int16))
    coh = TM.coherence(model, texts)
    table = TM.describe(model, labels, coh)
    table.to_csv(d / "topics.csv", index=False)

    # the paper's outlet-level topic test, exactly as analyses.themes.run builds it
    a = pd.DataFrame({"article_id": ids["article_id"], "topic": labels})
    a = a.merge(ctx.data.articles()[["article_id", "outlet"]], on="article_id", how="inner")
    a["group"] = a["outlet"].map(ctx.registry.groups())
    a = a[a["group"].notna() & (a["topic"] >= 0)].rename(columns={"topic": "unit"})
    share = a["unit"].value_counts(normalize=True).reindex(model.topics, fill_value=0)
    sup = AT.support(a, share.index)
    reasons = {u: AT.why_untested(sup.loc[u], v, t) for u, v in share.items()}
    selected = [u for u in share.index if not reasons[u]]
    tests = AT.test_units(a, None, selected, ctx)
    if len(tests):
        tests.insert(1, "share", tests["unit"].map(share))
    tests.to_csv(d / "tests.csv", index=False)

    holm = tests.get("topic_p_mean_student_holm", pd.Series(dtype=float))
    quality = dict(
        model=key, data=data, seed=seed, fit_articles=int(len(pos)), topics=len(model.topics),
        selected=len(selected), not_tested={str(u): r for u, r in reasons.items() if r},
        significant_holm=int((holm < 0.05).sum()),
        npmi_mean=float(np.nanmean(coh)) if len(coh) else float("nan"),
        diversity=Q.diversity(model.words),
        **{k: v for k, v in model.info.items() if not isinstance(v, (np.ndarray, list))},
        seconds=round(time.time() - t0),
    )
    write_json(d / "quality.json", quality)
    log.info("%s: %s", name, {k: quality[k] for k in
             ("hdbscan_topics", "hdbscan_outliers", "npmi_mean", "diversity", "selected", "significant_holm",
              "seconds")})


def fit(key: str, data: str, seeds: list[int]) -> None:
    settings, articles_csv, ids = settings_and_ids()
    x = load_vectors(settings, key, ids)
    ctx = Context.from_settings(settings)
    all_texts = None
    if data == "b":
        by_id = F._texts_of(articles_csv, set(ids["article_id"]))
        all_texts = [by_id[a] for a in ids["article_id"]]
        del by_id
    for seed in seeds:
        fit_one(key, data, seed, settings, articles_csv, ids, x, ctx, all_texts)


# -------------------------------------------------------------------------------------------------- summary

NAMED = {
    "air travel": "aeroportul",
    "weather alerts": "grade",
    "heat waves": "căldură",
    "religious": "dumnezeu",
    "artificial intelligence": "artificială",
}
FIRST3 = (13, 1013, 2013)
HOLM = "topic_p_mean_student_holm"


def best_jaccard(target: np.ndarray, labels: np.ndarray) -> tuple[int, float]:
    sizes = np.bincount(labels[labels >= 0])
    ks, both = np.unique(labels[target & (labels >= 0)], return_counts=True)
    if not len(ks):
        return -1, 0.0
    j = both / (target.sum() + sizes[ks] - both)
    i = int(np.argmax(j))
    return int(ks[i]), float(j[i])


def named_topics(ref_topics: pd.DataFrame) -> dict[str, int]:
    out = {}
    for name, first in NAMED.items():
        hit = ref_topics[ref_topics["label"].astype(str).str.split(",").str[0].str.strip() == first]
        if len(hit) != 1:
            raise SystemExit(f"{name}: {len(hit)} reference topics whose label starts with '{first}'")
        out[name] = int(hit["topic"].iloc[0])
    return out


def summary(ids: pd.Series, ref_dir: Path) -> None:
    from sklearn.metrics import adjusted_rand_score as ari

    S = OUT / "summary"
    S.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 50)

    fits = []
    for d in sorted((OUT / "fits").iterdir()):
        if not (d / "quality.json").exists():
            continue
        q = json.loads((d / "quality.json").read_text())
        fits.append(dict(fit=d.name, **{k: q.get(k) for k in (
            "model", "data", "seed", "fit_articles", "topics", "hdbscan_topics", "hdbscan_outliers", "npmi_mean",
            "diversity", "selected", "significant_holm", "seconds")}))
    fits = pd.DataFrame(fits)
    fits["collapsed"] = fits["hdbscan_topics"] < 30
    labels = {f: np.load(OUT / "fits" / f / "labels.npy").astype(np.int32) for f in fits["fit"]}
    tests = {f: pd.read_csv(OUT / "fits" / f / "tests.csv") for f in fits["fit"]}
    log.info("%d fits; collapsed: %s", len(fits), list(fits.loc[fits["collapsed"], "fit"]))

    allt = pd.concat(tests.values(), ignore_index=True)
    share_d = allt["article_share_unreliable"] - allt["article_share_reliable"]
    med_d = allt["topic_median_b"] - allt["topic_median_a"]
    r_pooled = np.corrcoef(allt["topic_pooled_diff"], share_d)[0, 1]
    r_b_unrel = np.corrcoef(med_d, share_d)[0, 1]
    r_mean = np.corrcoef(allt["topic_mean_diff"], med_d)[0, 1]
    sign_pooled = 1 if r_pooled > 0 else -1
    sign_mean = (1 if r_mean > 0 else -1) * (1 if r_b_unrel > 0 else -1)
    orient = dict(r_pooled_vs_share=r_pooled, r_medianb_vs_share=r_b_unrel, r_mean_vs_median=r_mean,
                  sign_mean=sign_mean, sign_pooled=sign_pooled)
    write_json(S / "orientation.json", orient)

    def oriented(t: pd.DataFrame) -> pd.DataFrame:
        t = t.copy()
        t["diff_listed_minus_established"] = sign_mean * t["topic_mean_diff"]
        t["pooled_listed_minus_established"] = sign_pooled * t["topic_pooled_diff"]
        t["significant"] = t[HOLM] < 0.05
        return t

    tests = {f: oriented(t) for f, t in tests.items()}

    sig_rows = []
    for f, t in tests.items():
        words = pd.read_csv(OUT / "fits" / f / "topics.csv").set_index("topic")["words"]
        for _, r in t[t["significant"]].iterrows():
            sig_rows.append(dict(fit=f, topic=int(r["unit"]), share=r["share"],
                                 words=" ".join(str(words.get(r["unit"], "")).split()[:5]),
                                 diff=r["diff_listed_minus_established"],
                                 pooled=r["pooled_listed_minus_established"], p_holm=r[HOLM]))
    sig = pd.DataFrame(sig_rows, columns=["fit", "topic", "share", "words", "diff", "pooled", "p_holm"])
    sig.to_csv(S / "significant_topics.csv", index=False)
    cnt = sig.assign(listed_more=sig["diff"] > 0).groupby("fit")["listed_more"].agg(["size", "sum"])
    fits["sig_listed_more"] = fits["fit"].map(cnt["sum"]).fillna(0).astype(int)
    fits["sig_established_more"] = fits["significant_holm"] - fits["sig_listed_more"]
    fits.to_csv(S / "fits.csv", index=False)

    ref = pd.read_csv(ref_dir / "assignments.csv", dtype={"article_id": str})
    ref = ref.set_index("article_id")["topic"].reindex(ids).fillna(-9).astype(int).to_numpy()
    ref_topics = pd.read_csv(ref_dir / "topics.csv")
    eval_pos = np.sort(np.random.default_rng(13).choice(
        np.load(OUT / "fits" / "bge_m3-a-13" / "sample_positions.npy"), 5000, replace=False))

    pair_rows = []
    for (model, data), g in fits.groupby(["model", "data"]):
        for a, b in itertools.combinations(g.itertuples(), 2):
            la, lb = labels[a.fit], labels[b.fit]
            pair_rows.append(dict(model=model, data=data, a=a.fit, b=b.fit, seed_a=a.seed, seed_b=b.seed,
                                  any_collapsed=bool(a.collapsed or b.collapsed),
                                  ari_eval5000=ari(la[eval_pos], lb[eval_pos]), ari_all=ari(la, lb)))
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(S / "stability_pairs.csv", index=False)
    stab = []
    for (model, data), g in pairs.groupby(["model", "data"]):
        f = fits[(fits["model"] == model) & (fits["data"] == data)]
        first3 = g["seed_a"].isin(FIRST3) & g["seed_b"].isin(FIRST3)
        ok = ~g["any_collapsed"]
        row = dict(model=model, data=data, fits=len(f), collapsed=int(f["collapsed"].sum()))
        for lab, m in (("all", slice(None)), ("excl_collapsed", ok)):
            s_ = g[m]
            row[f"ari_{lab}"] = s_["ari_eval5000"].mean()
            row[f"ari_{lab}_min"] = s_["ari_eval5000"].min()
            row[f"ari_{lab}_max"] = s_["ari_eval5000"].max()
            row[f"pairs_{lab}"] = len(s_)
            row[f"ari_{lab}_allarticles"] = s_["ari_all"].mean()
        row["ari_first3_all"] = g.loc[first3, "ari_eval5000"].mean()
        row["ari_first3_excl_collapsed"] = g.loc[first3 & ok, "ari_eval5000"].mean()
        stab.append(row)
    stab = pd.DataFrame(stab)
    stab.to_csv(S / "stability.csv", index=False)

    emb = []
    for data in ("a", "b"):
        for m1, m2 in itertools.combinations(MODELS, 2):
            f1, f2 = f"{m1}-{data}-13", f"{m2}-{data}-13"
            if f1 in labels and f2 in labels:
                emb.append(dict(data=data, a=m1, b=m2, ari_eval5000=ari(labels[f1][eval_pos], labels[f2][eval_pos]),
                                ari_all=ari(labels[f1], labels[f2]),
                                any_collapsed=bool(fits.set_index("fit").loc[[f1, f2], "collapsed"].any())))
    for m in MODELS:
        f1, f2 = f"{m}-a-13", f"{m}-b-13"
        if f1 in labels and f2 in labels:
            emb.append(dict(data="a vs b", a=f1, b=f2, ari_eval5000=ari(labels[f1][eval_pos], labels[f2][eval_pos]),
                            ari_all=ari(labels[f1], labels[f2]),
                            any_collapsed=bool(fits.set_index("fit").loc[[f1, f2], "collapsed"].any())))
    keep = ref >= 0
    for f in fits["fit"]:
        emb.append(dict(data="reference", a="reference", b=f, ari_eval5000=ari(ref[eval_pos], labels[f][eval_pos]),
                        ari_all=ari(ref[keep], labels[f][keep]),
                        any_collapsed=bool(fits.set_index("fit").loc[f, "collapsed"])))
    emb = pd.DataFrame(emb)
    emb.to_csv(S / "embeddings_ari.csv", index=False)

    named_ids = named_topics(ref_topics)
    mapping = pd.DataFrame([dict(named=n, reference_topic=t,
                                 reference_label=ref_topics.set_index("topic").loc[t, "label"],
                                 reference_articles=int((ref == t).sum())) for n, t in named_ids.items()])
    mapping.to_csv(S / "named_mapping.csv", index=False)
    named_rows = []
    for name, rt in named_ids.items():
        target = ref == rt
        for f in fits["fit"]:
            k, j = best_jaccard(target, labels[f])
            t = tests[f].set_index("unit")
            r = t.loc[k] if k in t.index else None
            words = pd.read_csv(OUT / "fits" / f / "topics.csv").set_index("topic")["words"]
            named_rows.append(dict(
                named=name, fit=f, **fits.set_index("fit").loc[f, ["model", "data", "seed", "collapsed"]].to_dict(),
                topic=k, jaccard=j, articles=int((labels[f] == k).sum()),
                words=" ".join(str(words.get(k, "")).split()[:5]), tested=r is not None,
                diff=None if r is None else r["diff_listed_minus_established"],
                pooled=None if r is None else r["pooled_listed_minus_established"],
                p_holm=None if r is None else r[HOLM], significant=bool(r is not None and r["significant"])))
    named = pd.DataFrame(named_rows)
    named.to_csv(S / "named_topics.csv", index=False)
    ns = []
    groups = list(named.groupby(["named", "model", "data"])) + [((n, "ALL", "ALL"), g) for n, g in named.groupby("named")]
    for (name, model, data), g in groups:
        m = g[g["jaccard"] >= 0.5]
        ns.append(dict(named=name, model=model, data=data, fits=len(g), collapsed=int(g["collapsed"].sum()),
                       matched=len(m), significant=int(m["significant"].sum()),
                       sig_listed_more=int((m["significant"] & (m["diff"] > 0)).sum()),
                       diff_min=m["diff"].min(), diff_max=m["diff"].max(),
                       jaccard_min=g["jaccard"].min(), jaccard_max=g["jaccard"].max()))
    ns = pd.DataFrame(ns)
    ns.to_csv(S / "named_summary.csv", index=False)

    print("\nFITS\n", fits.drop(columns=["seconds"]).to_string(index=False))
    print("\nSTABILITY (ARI on the 5000 evaluation articles)\n", stab.round(3).to_string(index=False))
    print("\nBETWEEN EMBEDDINGS AND WITH THE REFERENCE\n", emb.round(3).to_string(index=False))
    print("\nNAMED TOPICS of the reference\n", mapping.to_string(index=False))
    print("\nNAMED TOPICS per setting\n", ns.round(4).to_string(index=False))
    print("\nSIGNIFICANT TOPICS (Holm)\n", sig.round(4).to_string(index=False))
    print("\norientation:", {k: round(v, 3) for k, v in orient.items()})
    log.info("written %s", S)


# ---------------------------------------------------------------------------------------------------- main


def main() -> None:
    global CONFIG, OUT
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=CONFIG)
    p.add_argument("--out", default=None)
    sub = p.add_subparsers(dest="stage", required=True)
    sub.add_parser("check")
    e = sub.add_parser("embed")
    e.add_argument("--model", choices=list(MODELS), required=True)
    f = sub.add_parser("fit")
    f.add_argument("--model", choices=list(MODELS), required=True)
    f.add_argument("--data", choices=["a", "b"], required=True)
    f.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    r = sub.add_parser("summary")
    r.add_argument("--reference", default=None)
    args = p.parse_args()
    CONFIG = args.config
    OUT = Path(args.out) if args.out else Path(load_settings(CONFIG).path("results")) / "ablation"
    if args.stage == "check":
        check()
    elif args.stage == "summary":
        settings = load_settings(CONFIG)
        ids = pd.read_csv(emb_dir(settings, "bge_m3") / "articles.csv", dtype=str, keep_default_na=False)["article_id"]
        ref = Path(args.reference) if args.reference else Path(settings.path("data")) / "themes" / "bertopic"
        summary(ids, ref)
    elif args.stage == "embed":
        embed(args.model)
    else:
        fit(args.model, args.data, args.seeds)


if __name__ == "__main__":
    main()
