#!/usr/bin/env python
"""Reproduction check: BGE-M3 x balanced sample x 5 seeds against the paper's fit (--reference, default
<data>/themes/bertopic).

Prints only ids-free statistics, topic numbers and top words. Run from the repository root:
  python scripts/ablation_reproduce.py [--config config/default.toml] [--out DIR] [--reference DIR]
Writes <out>/reproduce/{fits.csv,ari.csv,match_seed13.csv}.
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score as ari

from rona_outlets.config import load_settings

p = argparse.ArgumentParser()
p.add_argument("--config", default="config/default.toml")
p.add_argument("--out", default=None)
p.add_argument("--reference", default=None)
args = p.parse_args()
settings = load_settings(args.config)
ABL = Path(args.out) if args.out else Path(settings.path("results")) / "ablation"
REF = Path(args.reference) if args.reference else Path(settings.path("data")) / "themes" / "bertopic"
FITS = ABL / "fits"
OUT = ABL / "reproduce"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [13, 1013, 2013, 3013, 4013]

ids = pd.read_csv(Path(settings.path("data")) / "embeddings" / settings.embeddings.name / "articles.csv",
                  dtype=str)["article_id"]
names = [f"bge_m3-a-{s}" for s in SEEDS if (FITS / f"bge_m3-a-{s}" / "quality.json").exists()]
print("fits found:", names)
labels = {n: np.load(FITS / n / "labels.npy").astype(int) for n in names}

# reference: the paper's original fit, on the shared ids
ref = pd.read_csv(REF / "assignments.csv", dtype={"article_id": str})
ref = ref.set_index("article_id")["topic"].reindex(ids)
print(f"reference: {ref.notna().sum()} of {len(ids)} ids matched; topics {ref.nunique()}")
ref_topics = pd.read_csv(REF / "topics.csv")
labels["reference"] = ref.fillna(-9).astype(int).to_numpy()

# quality per fit
rows = []
for n in names:
    q = json.loads((FITS / n / "quality.json").read_text())
    sizes = np.bincount(labels[n][labels[n] >= 0])
    rows.append(dict(fit=n, **{k: q.get(k) for k in ("fit_articles", "topics", "hdbscan_topics", "hdbscan_outliers",
                     "npmi_mean", "diversity", "selected", "significant_holm", "seconds")},
                     size_min=int(sizes.min()), size_median=int(np.median(sizes)), size_max=int(sizes.max())))
r = ref_topics["articles"].to_numpy()
rows.append(dict(fit="reference", topics=len(r), npmi_mean=ref_topics["npmi"].mean(),
                 size_min=int(r.min()), size_median=int(np.median(r)), size_max=int(r.max())))
fits = pd.DataFrame(rows)
fits.to_csv(OUT / "fits.csv", index=False)
print("\n", fits.to_string(index=False))

# ARI: (1) the paper's evaluation set: 5000 articles drawn with default_rng(13) from the seed-13 sample;
#      (2) all articles
evalsets = {"all": np.arange(len(ids))}
p13 = FITS / "bge_m3-a-13" / "sample_positions.npy"
if p13.exists():
    evalsets["eval5000"] = np.sort(np.random.default_rng(13).choice(np.load(p13), 5000, replace=False))
pairs = []
keys = names + ["reference"]
for (a, b) in itertools.combinations(keys, 2):
    m = (labels[a] >= 0) & (labels[b] >= 0)
    for e, pos in evalsets.items():
        pm = pos[m[pos]]
        pairs.append(dict(a=a, b=b, set=e, ari=ari(labels[a][pm], labels[b][pm])))
pairs = pd.DataFrame(pairs)
pairs.to_csv(OUT / "ari.csv", index=False)
seed_pairs = pairs[(pairs.a != "reference") & (pairs.b != "reference")]
first3 = [f"bge_m3-a-{s}" for s in SEEDS[:3]]
print("\nmean pairwise ARI between seeds:")
for e in evalsets:
    s = seed_pairs[seed_pairs.set == e]
    s3 = s[s.a.isin(first3) & s.b.isin(first3)]
    print(f"  {e}: first three {s3.ari.mean():.3f} (n={len(s3)}), all {s.ari.mean():.3f} (n={len(s)}); "
          f"range {s.ari.min():.3f}..{s.ari.max():.3f}")
print("ARI of each fit vs the paper's fit:")
print(pairs[pairs.b == "reference"].pivot(index="a", columns="set", values="ari").round(3).to_string())

# seed 13 vs reference: for each reference topic, the seed-13 topic with the largest Jaccard
if "bge_m3-a-13" in labels:
    f = labels["bge_m3-a-13"]
    rr = labels["reference"]
    ft = pd.read_csv(FITS / "bge_m3-a-13" / "topics.csv")
    wcol = next((c for c in ("words", "top_words", "representation") if c in ft.columns), None)
    tcol = "topic" if "topic" in ft.columns else ft.columns[0]
    words = ft.set_index(tcol)[wcol] if wcol else pd.Series(dtype=str)
    out = []
    for _, t in ref_topics.iterrows():
        a = rr == t["topic"]
        best = (None, 0.0)
        for k in np.unique(f[a]):
            b = f == k
            j = (a & b).sum() / (a | b).sum()
            if j > best[1]:
                best = (int(k), j)
        out.append(dict(ref_topic=t["topic"], ref_label=t["label"], ref_articles=t["articles"],
                        ref_words=" ".join(str(t["words"]).split()[:6]), fit_topic=best[0],
                        fit_articles=int((f == best[0]).sum()), jaccard=round(best[1], 3),
                        fit_words=" ".join(str(words.get(best[0], "")).split()[:6])))
    m = pd.DataFrame(out).sort_values("jaccard", ascending=False)
    m.to_csv(OUT / "match_seed13.csv", index=False)
    print(f"\nseed 13 vs paper, per paper topic (Jaccard >= 0.5: {(m.jaccard >= 0.5).sum()} of {len(m)}):")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    print(m.to_string(index=False))
    print("fit topics.csv columns:", list(ft.columns))
