<div align="center">

# More Than Meets the Label
### An Outlet-Level Framework for Estimands, Inference, and Evaluation in Source-Labeled News

Ana-Maria Luisa Mocanu, Ciprian-Octavian Truică, Elena-Simona Apostol

[![Python Version](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Built on outletwise](https://img.shields.io/badge/built%20on-outletwise-orange)](https://github.com/DS4AI-UPB/outletwise)

</div>

## Overview

Lists of unreliable sources label **outlets**, yet corpora built from them label every **article** with its outlet's
label, so comparisons silently treat articles as replicates of their group. This repository contains the code of
the paper, an outlet-level methodology for comparing groups of news outlets: 

1. **Two estimands.** The *pooled* difference (what a group publishes, weighted by volume) and the *typical-outlet*
   difference (whether the outlets that carry a label differ), and the condition under which they diverge.
2. **A partition of the variation between outlets** into the share the label accounts for and the share that lies
   between outlets of the same group.
3. **Outlet-level tests checked under the observed design.** Plain, studentized and CR2 tests, the wild cluster
   bootstrap, Mann-Whitney, a binomial mixed model and a beta-binomial model, each checked by simulation under the
   observed volumes and dispersions, plus a general simulation over 144 designs.
4. **Outlet-level checks of classifiers and of measurement with a language model.** Outlet-disjoint evaluation, an
   outlet probe, a second measuring model of another family, randomly drawn control passages, and hand validation
   by outlet.

The application compares 21 established Romanian newsrooms with the 10 outlets of a 2017 list of disinformation
sites that still publish news (335,420 articles, January to September 2026), with content measured by Gemma 4 31B
and checked with Qwen3.6 27B.

## Findings

1. **The estimand changes the answer.** Identity, sovereignty and values: pooled difference 6.4 points
   (p<sub>Holm</sub> = .023), typical-outlet difference 3.8 points (p<sub>Holm</sub> = .79).
2. **Studentizing restores control.** For the typical outlet, the studentized permutation test and Welch's test hold
   their level in all 96 simulated designs with a variance ratio up to 4; tests of the pooled difference reject true
   nulls in up to 39% of samples once outlets differ in volume and dispersion.
3. **The label accounts for little, with wide uncertainty.** Its share of the variation between outlets is
   estimated at zero in 7 of 16 comparisons and at most 21%, with intervals reaching 50%.
4. **Classifiers learn outlets.** Macro-F1 of the lexical classifier falls from .864 on random folds to .660 on unseen
   outlets; fine-tuned transformers fall from .901-.918 to .521-.549.
5. **Measurement checks.** The second model reproduces 13 of 14 directions; the selection of evaluative passages adds
   2.7 points to the tonal difference without creating it.
6. **With the outlet as the unit, few differences survive.** Across the 70 primary tests, only exclamation marks and
   one small topic (artificial intelligence) survive correction; heat waves survives only with its calibrated
   p-value, and air travel is not confirmed by the beta-binomial test that its flagged check requires.

## Paper to code

Paths starting with `outletwise/` are in the library; all other paths are under `src/rona_outlets/`.

| Paper                           | Analysis (`rona-outlets run --only ...`) | Code | Output |
|---------------------------------|---|---|---|
| Estimands (Eq. 1)               | every outlet-level analysis | `analyses/estimands.py`, `outletwise/outlet_level.py` | `results/<analysis>/*_tests.csv` |
| Partition of the variation      | `robustness` | `outletwise/clustering.py` | `tab_variance_partition.tex` |
| Tests under the observed design | `calibration` | `outletwise/calibration.py`, `outletwise/betabinomial.py`, `outletwise/glmm.py` | `fig_calibration.pdf` |
| General simulation              | `simstudy` | `outletwise/simstudy.py` | `tab_simstudy_size.tex` |
| MDE and equivalence             | `nulls`, `calibration` | `outletwise/power.py` | `tab_topics.tex`, `tab_tone.tex` |
| Analytic sample                 | `composition` | `analyses/composition.py` | `tab_corpus.tex`, `tab_outlets.tex` |
| Classifiers                     | `classification` (+ `embed`, `finetune`) | `analyses/classification.py`, `finetune.py` | `tab_baseline.tex`, `fig1_outlet_accuracy.pdf` |
| Style                           | `style` | `analyses/style.py` | `tab_style.tex` |
| Topics and tone                 | `topics`, `tone` | `analyses/topics.py`, `analyses/tone.py`, `analyses/units.py` | `tab_topics.tex`, `tab_tone.tex` |
| Robustness                      | `robustness`, `strata`, `models` | `analyses/robustness.py`, `analyses/strata.py` | `results/robustness/`, `results/strata/` |
| Checks of the measurement       | `models`, `agreement`, `selection`, `validation` | `analyses/models.py`, `analyses/selection.py`, `analyses/validation.py` | `tab_models.tex`, `tab_selection.tex` |
| Primary tests across families   | `primary` | `analyses/primary.py` | `tab_primary.tex` |
| Groups without labels           | `unsupervised` | `outletwise/multivariate.py` | `tab_unsupervised.tex` |
| Topic models and target themes  | `themes` | `themes/`, `analyses/themes.py` | `results/themes/` |
| Outlet vocabularies             | `vocabulary` | `stats/lexical.py` | `tab_words.tex`, `tab_neighbours.tex` |
| Macro-categories                | `macro_validation` | `analyses/macro_validation.py` | `macro_validation.pdf` |

Every difference is *listed minus established* (the code calls the groups `unreliable` and `reliable`).

## Setup

The outlet-level statistics (estimands, tests, calibration, the simulation study) live in a separate library,
[outletwise](https://github.com/DS4AI-UPB/outletwise), which this repository installs from
[PyPI](https://pypi.org/project/outletwise/) at a pinned version (`0.1.0`), so the paper's results do not change
when the library does. To work on both at once, install your local copy of the library after the steps below:
`python -m pip install -e ../outletwise`.

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip install -e . --no-deps
```

| File | For |
|---|---|
| `requirements.txt` | cleaning, verification, the annotation client, every analysis |
| `requirements-gpu.txt` | + torch, transformers, sentence-transformers, umap-learn (`embed`, `finetune`, BERTopic-style topics) |
| `requirements-dev.txt` | + pytest, ruff |
| `requirements-vllm.txt` | the vLLM server for the measuring models, in its own environment |
| `requirements-lock.txt` | the exact versions the results were produced with |

### Hardware

| Step | Needs |
|---|---|
| Measuring models (Gemma 4 31B, Qwen3.6 27B) served by vLLM | an 80 GB GPU (the paper used H100s, about 200 GPU-hours) |
| BGE-M3 embeddings, fine-tuning Romanian BERT and RoBERT-base | a 6 GB GPU is enough (`--config config/pc.toml`) |
| Fine-tuning XLM-R base | a GPU with more than 6 GB |
| Cleaning, verification and every analysis | CPU |

`hpc/` has the Slurm scripts used for the GPU steps (`site.sh` holds the account and partition).

## Data

**The article texts are protected by copyright and are not provided in this repository.** `data/` is empty; put
the scraper's article files in `data/raw/` (CSV with the columns `URL`, `Domain`, `Label`, `Title`,
`Published Date`, `Date Source`, `Author`, `Word Count`, `Text Hash`, `Fetch Method`, `Text`).

The text-free data of the paper (the URLs of every collected page, the passages without text, the labels of both
measuring models and of the coders, the topic models and the fine-tuned classifiers' predictions) are at Zenodo:
https://doi.org/10.5281/zenodo.XXXXXXX. Unpack the archive so that its `data/` replaces the repository's empty
`data/`; its README lists the analyses that run from it (`rona-outlets run --only composition topics tone ...`).
The analyses that tokenize article text need the texts, re-collected from the URLs; their outputs are in `results/`.

`config/` holds everything else the paper needs:

| File | Contents |
|---|---|
| `default.toml` | every setting that changes a result: cleaning, the measuring model, specifications, seeds, permutations |
| `qwen.toml` | the second measuring model (re-reads the passages Gemma selected) |
| `mass.toml` | the mass-audience listed outlets and the listed sites collected later, as a project of their own |
| `pc.toml` | smaller GPU batches for a 6 GB GPU (same results) |
| `audit_all.toml` | audit every annotated article instead of a sample |
| `outlets.csv` | the outlet registry: group, external ratings, flags (`agency`, `non_news`, `stratum`, ...) |
| `listed_sites_2017.csv` | the 70 entries of the 2017 list and what became of each |
| `taxonomy.json`, `macro_categories.json`, `other_split.json` | categories, macro-categories, the split of the residual category |
| `prompts/` | the passage-selection and target-extraction prompts |

## How to run

### A. Corpus and content measures

```bash
rona-outlets clean                       # data/raw -> data/articles.csv
rona-outlets verify corpus
rona-outlets annotate plan               # which articles the model reads
rona-outlets annotate run --shard 0/4    # one shard against a vLLM server (hpc/submit.sh 4 on Slurm)
rona-outlets annotate tables             # -> passages.csv, mentions_<source>.csv, annotated_<source>.csv
rona-outlets verify annotations
rona-outlets embed                       # BGE-M3 embeddings of articles and targets (GPU)
rona-outlets themes                      # BERTopic-style, LDA, NMF topics and target themes
rona-outlets finetune                    # transformer classifiers on the probe's folds (GPU)
```

The second measuring model and the extra strata use the same commands with `--config config/qwen.toml` or
`--config config/mass.toml`; set `[strata] data = "data/mass"` in `config/default.toml` for the stratum analysis.

The raw dates of two outlets that were fetched again are repaired with `scripts/repair_raw_dates.py`.

### B. Analyses, tables and figures

```bash
rona-outlets all                         # every analysis, then tables, figures and report
rona-outlets run --only simstudy         # the general simulation study (opt-in)
rona-outlets run --only topics tone      # a subset
rona-outlets run --resume                # skip analyses whose inputs and settings are unchanged
```

| Output | Contents |
|---|---|
| `results/<analysis>/*.csv` | every number, one folder per analysis |
| `results/tables/tab_*.tex` | the LaTeX rows of the tables |
| `results/figures/` | the figures (PDF and PNG) |
| `results/report.md` | the key numbers with their source files |
| `results/manifest.json` | the settings, library versions and a fingerprint of the inputs of each analysis |

### Checks outside the pipeline

| Script | What it does |
|---|---|
| `scripts/check_survivors.py` | the checks under the observed design of the differences that survive all 70 primary tests (`results/calibration/survivors.csv`); run with `--topics 22 13 28 --labels "air travel" "artificial intelligence" "heat waves"` |
| `scripts/bertopic_ablation.py`, `scripts/ablation_reproduce.py` | the 45 refits of the BERTopic-style model (`ablation/SUMMARY.md`; `hpc/ablation.sbatch` on Slurm) |
| `scripts/hand_validation/` | the coders' codebook and the script that checks, adjudicates and exports their workbooks |
| `scripts/export_validation_acat.py` | the hand validation in ACAT's consolidated export format |
| `scripts/prepare_release_data.py` | builds the text-free data release from the private data folder |
| `scripts/repair_raw_dates.py` | repairs the raw dates of two outlets that were fetched again |

### Without the data

```bash
rona-outlets demo /tmp/demo              # synthetic input tables with planted effects, every analysis
rona-outlets demo /tmp/demo --from-raw   # synthetic raw files, a rule-based stand-in for the model, every step
make test                                # pytest -q
```

## Commands

| Command | What it does |
|---|---|
| `clean`, `verify [corpus\|annotations]` | raw files -> corpus; checks of the raw files, corpus and model outputs |
| `annotate plan\|run\|status\|tables\|refine\|prompts` | the measuring model |
| `embed`, `themes`, `finetune` | embeddings, topic models and target themes, transformer classifiers |
| `run`, `tables`, `figures`, `report`, `all` | analyses and their outputs |
| `check-data` | which input tables exist and whether they follow the data contract |
| `validation-sample` | the hand-validation sample of the model's labels; the coders' workbooks are then checked, adjudicated and exported with `python scripts/hand_validation/collect_labels.py FOLDER COMMAND` (`pip install -e ".[validation]"`; `--help` lists the commands) |
| `numcheck FILE.tex` | numbers of a manuscript that occur in no result file |
| `demo FOLDER [--from-raw]` | a synthetic project, run end to end |

Every command takes `--config` (default `config/default.toml`), and `--data` and `--results` to point at other
folders.

## Config quick reference (`config/default.toml`)

- `seed`: every sampler, permutation, bootstrap and simulation starts from it (13).
- `[annotation]`: the measuring model, its prompts and decoding; fingerprinted when the work is planned.
- `[sample] exclude`: outlets outside the analytic sample (non-news domains and the extra strata).
- `[specifications.*]`: how mentions become outlet-level measures (units, minimum volumes).
- `[outlet_tests]`: 10,000 permutations; `[primary] tests`: the primary test of each family.
- `[calibration]`, `[simstudy]`: the checks of the tests (2,000 null datasets; the 144-design grid).
- `[power]`: the 5-point equivalence margin and the MDE search.
- `[robustness]`: leave-one-out, other group definitions, periods, thresholds.

## Citation

```bibtex
@article{mocanu2026label,
  author = {Mocanu, Ana-Maria Luisa and
            Truic{\u{a}}, Ciprian-Octavian and
            Apostol, Elena-Simona},
  title  = {More Than Meets the Label: An Outlet-Level Framework for Estimands, Inference, and Evaluation in
            Source-Labeled News},
  year   = {2026},
  note   = {Under review}
}
```

## License

The code is released under the [MIT License](LICENSE). The bundled Nunito fonts are under the SIL Open Font License
(`src/rona_outlets/reporting/fonts/OFL.txt`). The article texts are not part of this repository and remain under
the copyright of their publishers.
