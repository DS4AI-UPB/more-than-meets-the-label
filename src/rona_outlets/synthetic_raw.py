"""Synthetic raw scraper files with planted defects, for the tests and `rona-outlets demo --from-raw`."""

from __future__ import annotations

import csv
import shutil
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from rona_outlets.annotation.fake import LEXICON, NEGATIVE, POSITIVE
from rona_outlets.config import REPO_ROOT
from rona_outlets.corpus.raw import RAW_FIELDS
from rona_outlets.corpus.textrules import text_hash
from rona_outlets.synthetic import FAST, SyntheticDesign, make_registry, override_toml

VERBS = (
    "a anunțat ieri noi măsuri pentru județul Cluj",
    "a prezentat un raport despre situația din regiune",
    "a discutat cu reprezentanții sindicatelor după ședința de luni",
    "a transmis un comunicat despre planurile pentru anul viitor",
    "este acuzat că nu a respectat promisiunile făcute în campanie",
    "a primit mai multe sesizări de la cetățeni în ultima lună",
)
FILLER = (
    "Potrivit surselor, discuțiile vor continua și săptămâna viitoare.",
    "Datele oficiale arată că situația este mai complicată decât pare.",
    "Reprezentanții autorităților locale nu au dorit să facă alte declarații.",
    "Specialiștii spun că efectele se vor vedea abia după câteva luni.",
    "Mai multe detalii vor fi prezentate într-o conferință de presă.",
)
SECOND_PERSON = ("Voi ce credeți despre asta?", "Tu știi cine plătește de fapt?")
FIRST_PERSON = ("Eu am văzut totul cu ochii mei și nu am spus nimănui.", "Noi am plecat din sat în acea toamnă.")
ENGLISH = (
    "The government announced new measures on Monday after a long meeting with the unions. "
    "Officials said the plan would be presented to parliament next week, and critics called it a failure. "
) * 4

MACRO_TARGETS: dict[str, list[str]] = {}
for _t, _c in LEXICON.items():
    MACRO_TARGETS.setdefault(_c, []).append(_t)


@dataclass(frozen=True)
class RawDesign:
    reliable_outlets: int = 8
    unreliable_outlets: int = 6
    articles: tuple[int, int] = (45, 70)
    seed: int = 11


def _sentence(rng: np.random.Generator, target: str, p_neg: float, p_pos: float) -> str:
    verb = VERBS[int(rng.integers(len(VERBS)))]
    u = rng.random()
    if u < p_neg:
        tail = f", iar opoziția a spus că totul este {NEGATIVE[int(rng.integers(len(NEGATIVE)))]}"
    elif u < p_neg + p_pos:
        tail = f", iar specialiștii au spus că rezultatul este {POSITIVE[int(rng.integers(len(POSITIVE)))]}"
    else:
        tail = ""
    return f"{target[0].upper()}{target[1:]} {verb}{tail}."


def make_raw(d: RawDesign = RawDesign()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(raw article rows in the scraper's columns, registry)."""
    rng = np.random.default_rng(d.seed)
    reg = make_registry(SyntheticDesign(reliable_outlets=d.reliable_outlets, unreliable_outlets=d.unreliable_outlets))
    cats = list(MACRO_TARGETS)
    rows: list[dict] = []
    unreliable = reg.loc[reg["group"] == "unreliable", "outlet"].tolist()
    storyteller = unreliable[0]
    crawl_dated = set(reg.loc[reg["crawl_dated"] == "true", "outlet"])
    agency = reg.loc[reg["agency"] == "true", "outlet"].iloc[0]
    for _, o in reg.iterrows():
        outlet, group = o["outlet"], o["group"]
        is_u = group == "unreliable"
        weights = np.ones(len(cats))
        for c in ("SUVERANITATE_IDENTITATE", "RELIGIE_VALORI"):
            weights[cats.index(c)] = 4.0 if is_u else 0.4
        weights /= weights.sum()
        p_neg = float(np.clip(0.28 + (0.12 if is_u else 0) + rng.normal(0, 0.04), 0.05, 0.9))
        newsletter = f"Abonează-te la newsletterul {outlet} și primești zilnic cele mai importante știri din țară."
        for j in range(int(rng.integers(*d.articles))):
            n_sent = int(rng.integers(70, 110)) if outlet == storyteller else int(rng.integers(8, 28))
            focus = [cats[int(rng.choice(len(cats), p=weights))] for _ in range(2)]
            paragraphs, para = [], []
            for k in range(n_sent):
                if rng.random() < 0.55:
                    cat = focus[int(rng.integers(2))] if rng.random() < 0.8 else cats[int(rng.integers(len(cats)))]
                    targets = MACRO_TARGETS[cat]
                    para.append(_sentence(rng, targets[int(rng.integers(len(targets)))], p_neg, 0.15))
                else:
                    para.append(FILLER[int(rng.integers(len(FILLER)))])
                if is_u and outlet != storyteller and rng.random() < 0.08:
                    para.append(SECOND_PERSON[int(rng.integers(2))].replace("?", "?!"))
                if outlet == storyteller and rng.random() < 0.15:
                    para.append(FIRST_PERSON[int(rng.integers(2))])
                if len(para) >= 4 or k == n_sent - 1:
                    paragraphs.append(" ".join(para))
                    para = []
            title = f"{'ȘOC! ' if is_u and rng.random() < 0.3 else ''}Știrea {j} de la {outlet.split('.')[0]}"
            if rng.random() < 0.15:
                paragraphs.insert(0, title)
            if rng.random() < 0.7:
                paragraphs.append(newsletter)
            if rng.random() < 0.2:
                paragraphs.insert(len(paragraphs) // 2, "Citește și: alte știri importante ale zilei")
            if rng.random() < 0.1:
                paragraphs.insert(1, "Foto: arhivă")
            text = "\n".join(paragraphs)
            if outlet in crawl_dated:
                published, source = "", "unknown"
            else:
                day = date(2026, 1, 1) + timedelta(days=int(rng.integers(0, 272)))
                published, source = day.isoformat(), "meta"
            rows.append(_raw_row(f"https://{outlet}/stiri/{j}", outlet, group, title, published, source, text))
        rows.append(_raw_row(f"https://{outlet}/en/1", outlet, group, "English", "2026-03-01", "meta", ENGLISH))
        rows.append(_raw_row(f"https://{outlet}/scurt", outlet, group, "Scurt", "2026-03-02", "meta", "Pe scurt: nu."))
        rows.append(_raw_row(f"https://{outlet}/gol", outlet, group, "Gol", "2026-03-03", "meta", ""))
        rows.append(dict(rows[-4]))
        copy = dict(rows[-6])
        copy["URL"] = copy["URL"] + "-copie"
        rows.append(copy)
    src = next(r for r in rows if r["Domain"] == agency and r["Text"] and "/en/" not in r["URL"])
    rows.append({**src, "URL": f"https://{unreliable[1]}/preluare", "Domain": unreliable[1], "Label": "fake"})
    rows[3]["Published Date"] = "2025-12-30"
    for j in range(5):
        rows.append(
            _raw_row(
                f"https://necunoscut.ro/{j}", "necunoscut.ro", "reliable", "T", "2026-05-01", "meta", rows[j]["Text"]
            )
        )
    return pd.DataFrame(rows, columns=list(RAW_FIELDS)), reg


def _raw_row(url, outlet, group, title, published, source, text) -> dict:
    return {
        "URL": url,
        "Domain": outlet,
        "Label": "real" if group == "reliable" else "fake",
        "Title": title,
        "Published Date": published,
        "Date Source": source,
        "Author": "",
        "Word Count": str(len(text.split())),
        "Text Hash": text_hash(text),
        "Fetch Method": "http",
        "Text": text,
    }


def write_raw_project(folder: str | Path, design: RawDesign = RawDesign(), fast: bool = True) -> Path:
    """A project folder with config/ and data/raw/; returns the settings file."""
    out = Path(folder)
    (out / "config").mkdir(parents=True, exist_ok=True)
    (out / "data" / "raw").mkdir(parents=True, exist_ok=True)
    raw, reg = make_raw(design)
    reg.to_csv(out / "config" / "outlets.csv", index=False)
    raw.to_csv(out / "data" / "raw" / "articles_2026.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    pd.DataFrame(
        [{"URL": "https://x.ro/404", "Domain": "x.ro", "Label": "real", "Reason": "not_found", "Detail": ""}]
    ).to_csv(out / "data" / "raw" / "articles_2026_rejected.csv", index=False)
    for f in ("macro_categories.json", "taxonomy.json"):
        shutil.copy(REPO_ROOT / "config" / f, out / "config" / f)
    shutil.copytree(REPO_ROOT / "config" / "prompts", out / "config" / "prompts", dirs_exist_ok=True)
    story = reg.loc[reg["group"] == "unreliable", "outlet"].iloc[0]
    overrides = {
        ("annotation", "source"): '"rules"',
        ("annotation", "model"): '"rule-based"',
        ("annotation", "concurrency"): "8",
        ("annotation.passages", "random_control_share"): "0.25",
        ("models", "primary"): '"rules"',
        ("embeddings", "model"): '"lsa"',
        ("embeddings", "dimensions"): "64",
        ("themes", "fit_sample"): "600",
        ("themes", "stability_runs"): "2",
        ("themes.bertopic", "min_cluster_size"): "15",
        ("themes.bertopic", "topics"): "10",
        ("themes.lda", "topics"): "8",
        ("themes.nmf", "topics"): "8",
        ("themes.targets", "themes"): "8",
        ("themes.targets", "max_cluster"): "200",
        **(FAST if fast else {}),
    }
    text = override_toml((REPO_ROOT / "config" / "default.toml").read_text(encoding="utf-8"), overrides)
    text = text.replace('"secretele.com"', f'"{story}"').replace(
        'e4b = "Gemma 4 E4B"', 'e4b = "Gemma 4 E4B"\nrules = "Rule-based stand-in"'
    )
    path = out / "config" / "settings.toml"
    path.write_text("# synthetic raw project written by rona_outlets.synthetic_raw\n" + text, encoding="utf-8")
    return path
