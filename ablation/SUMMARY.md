# BERTopic ablation: summary

A robustness check of the paper's 30-topic BERTopic tests, not a search for a better model. Code:
`scripts/bertopic_ablation.py` (stages `check`, `embed`, `fit`, `summary`) and `scripts/ablation_reproduce.py`; every
fit uses the paper's settings and the package's own fitting, labelling, quality and outlet-level test code. The
reference is the paper's topic model, `data/themes/bertopic` (`summary --reference`). Tables are in `summary/`;
the printed output is in `summary_output.txt`. The fits themselves (`fits/`: each article's topic, the topics and the tests of every fit) are in the data release, in `ablation_fits.zip`.

## Design

* **Embeddings:**
  * BGE-M3 (the paper's; vectors from `rona-outlets embed`);
  * multilingual-e5-large (`passage: ` prefix, 512 tokens);
  * Qwen3-Embedding-4B (no instruction, 1,024 tokens);
  * paraphrase-multilingual-mpnet-base-v2 (128 tokens, so it reads only about the first 80–100 words).

  All four embed the paper's text: the title and the first 300 words.
* **Fitting data:**
  * `a`: the paper's balanced sample (40,357 articles, at most 1,765 per outlet, drawn with the seed);
  * `b`: all 335,478 articles.
* **Seeds:** 13, 1013, 2013, 3013 and 4013, used for both the sample and the model, as in the paper's stability
  check. BGE-M3 × `a` has 10 seeds (up to 9013).

  That makes 45 fits. Every fit assigns every article and runs the paper's outlet-level test (studentized
  permutation test of the typical-outlet difference, Holm over the selected topics).
* **Collapse,** defined before the other settings were fitted: HDBSCAN finds fewer than 30 clusters, so the merge
  cannot reach 30 topics. Every fit is kept.
* **Named topics** are the reference's topics whose label starts with:
  * *aeroportul* (air travel, topic 22);
  * *grade* (weather alerts, 20);
  * *căldură* (heat waves, 28);
  * *dumnezeu* (religious, 8);
  * *artificială* (artificial intelligence, 13).

  A fit contains a named topic when one of its topics has a Jaccard index of at least 0.5 with the named topic's
  articles, over all 335,478 articles.

## Results

**Same seed, other machine.** BGE-M3 × `a` × seed 13, fitted on the cluster, agrees with the paper's fit at an ARI of
0.88 (evaluation set) and 0.86 (all articles). Same code, settings and data: UMAP and HDBSCAN are not bit-for-bit
reproducible across machines.

**Collapses.** 6 of 25 fits on the balanced sample collapse, and none of 20 on all articles (245–354 HDBSCAN
clusters):

| Setting | Collapsed fits | Seeds |
|---|---|---|
| BGE-M3 × a | 1 of 10 | 1013 |
| e5 × a | 1 of 5 | 3013 |
| mpnet × a | 2 of 5 | 1013, 4013 |
| Qwen3 × a | 2 of 5 | 2013, 4013 |

In a collapsed fit, HDBSCAN finds 2–5 clusters and one holds most articles. The merge cannot split that cluster, so
the fit has fewer than 30 usable topics. The paper's own stability figure (0.20, from 3 fits) includes such a
collapse.

**Stability:** mean pairwise ARI between seeds, on the paper's 5,000-article evaluation set.

| Setting | All fits | Collapsed fits excluded |
|---|---|---|
| BGE-M3 × a | 0.59 | 0.73 |
| e5 × a | 0.41 | 0.67 |
| mpnet × a | 0.31 | 0.69 |
| Qwen3 × a | 0.32 | 0.71 |
| BGE-M3 × b | 0.50 | (no collapse) |
| e5 × b | 0.51 | (no collapse) |
| mpnet × b | 0.57 | (no collapse) |
| Qwen3 × b | 0.60 | (no collapse) |

**Between embeddings** (seed 13): ARI 0.41–0.56 on the balanced sample, 0.23–0.48 on all articles; balanced vs. all
articles for the same embedding, 0.33–0.53. Agreement with the paper's fit:

| Fits | ARI with the paper's fit |
|---|---|
| BGE-M3 × a, not collapsed | 0.68–0.88 |
| other embeddings × a, not collapsed | 0.48–0.61 |
| all articles | 0.24–0.49 |
| collapsed fits | 0.01–0.03 |

**Named topics.** Each cell gives the fits that contain the topic / those in which it differs after Holm correction.

| Topic | BGE-M3 a (10) | BGE-M3 b (5) | e5 a (5) | e5 b (5) | mpnet a (5) | mpnet b (5) | Qwen3 a (5) | Qwen3 b (5) | All (45) |
|---|---|---|---|---|---|---|---|---|---|
| weather alerts | 9 / 7 | 5 / 4 | 4 / 2 | 5 / 0 | 3 / 3 | 0 / 0 | 3 / 3 | 4 / 4 | 33 / 23 |
| artificial intelligence | 9 / 8 | 3 / 2 | 4 / 3 | 4 / 0 | 2 / 2 | 0 / 0 | 3 / 0 | 3 / 2 | 28 / 17 |
| heat waves | 7 / 7 | 0 / 0 | 1 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 8 / 8 |
| air travel | 4 / 3 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 0 | 0 / 0 | 6 / 3 |
| religious | 6 / 0 | 0 / 0 | 2 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 0 | 0 / 0 | 9 / 0 |

**Direction.** Across the 45 fits, 61 topic differences are significant after Holm correction, 0 to 3 per fit, and
listed outlets cover the topic less in every one of them. The orientation was checked from the data
(`summary/orientation.json`).

## Reading

Which topics reach significance depends on the topic model: the embedding, the fitting data, the seed and even the
machine. What does not depend on it is the direction: every significant difference in every fit is a topic that
listed outlets cover less.

Of the topics named in the paper:
* **Weather alerts and artificial intelligence** recur most often and differ in most fits that contain them.
* **Heat waves** is a topic of the BGE-M3 model fitted on balanced samples. It forms a topic of its own in 7 of those
  10 fits, plus 1 other fit, and differs significantly every time it forms one.
* **Air travel** recurs in 6 fits and differs in 3.
* **The religious topic** never differs.

## Provenance

* The embeddings (other than BGE-M3) and the fits were run on a GPU cluster with `hpc/ablation.sbatch`.
* `summary` was run against the paper's topic model.
