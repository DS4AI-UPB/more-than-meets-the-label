"""A synthetic project with planted properties, for the tests and for `rona-outlets demo`."""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from rona_outlets.config import REPO_ROOT
from rona_outlets.utils.io import load_json

SHARED = (
    "guvernul ministrul autoritățile măsurile economia bugetul spitalul primăria orașul județul profesorii "
    "elevii medicii fermierii investițiile drumul parlamentul tribunalul ancheta raportul prețurile "
    "salariile pentru după care despre prin către foarte doar acum încă toate astfel este"
).split()
RELIABLE_WORDS = "potrivit declarat comunicat datele institutul procent milioane oficial conform surse".split()
UNRELIABLE_WORDS = "globaliștii sistemul trădătorii adevărul ascuns manipularea elitele complot tăcerea".split()
SECOND = ["tu", "voi", "dumneavoastră"]
FIRST = ["eu", "meu", "mea", "noi"]
POLARITY = ("positive", "neutral", "negative")
TARGETS = [
    "Guvernul",
    "Ministrul",
    "Primăria",
    "Parlamentul",
    "Biserica",
    "Președintele",
    "Spitalul",
    "DNA",
    "Comisia Europeană",
    "Rusia",
    "NATO",
    "Poliția",
    "Televiziunea",
    "Universitatea",
    "Tribunalul",
]
RELATIONS = ("EVALUEAZA_NEGATIV", "EVALUEAZA_POZITIV", "DECLARA_DESPRE", "ACUZA", "ALTA")


def _reserved_draws(rng: np.random.Generator, n: int | None = None) -> None:
    if n is None:
        rng.integers(0, 6)
    else:
        rng.random(n)
        rng.integers(0, 2, n)


FAST = {
    ("outlet_tests", "permutations"): "999",
    ("outlet_tests", "bootstrap"): "499",
    ("vocabulary", "neighbour_permutations"): "2000",
    ("vocabulary", "matched_min_articles"): "30",
    ("vocabulary", "matched_tokens"): "3000",
    ("power", "reps"): "40",
    ("power", "permutations"): "99",
    ("power", "bootstrap"): "499",
    ("power", "step"): "0.05",
    ("robustness", "jackknife_permutations"): "199",
    ("robustness", "wild_bootstrap"): "999",
    ("classification", "heldout_repeats"): "2",
}

FAST_CALIBRATION = {
    ("calibration", "sims"): "60",
    ("calibration", "permutations"): "99",
    ("calibration", "wild_reps"): "99",
    ("calibration", "mde_reps"): "20",
    ("calibration", "mde_step"): "0.05",
}


@dataclass(frozen=True)
class SyntheticDesign:
    reliable_outlets: int = 12
    unreliable_outlets: int = 9
    articles: tuple[int, int] = (40, 110)
    annotated_per_outlet: int = 30
    seed: int = 7


def _categories() -> dict[str, list[str]]:
    macros = load_json(REPO_ROOT / "config" / "macro_categories.json")
    return {m["id"]: m["categories"] for m in macros["macro_categories"]}


def make_registry(d: SyntheticDesign) -> pd.DataFrame:
    rows = []
    for i in range(d.reliable_outlets):
        rows.append(
            {
                "outlet": f"stiri{chr(97 + i)}.ro",
                "group": "reliable",
                "agency": str(i < 3).lower(),
                "mbfc_rating": "high" if i % 3 == 0 else "",
                "corroborated_by": "",
                "non_news": "false",
                "crawl_dated": str(i == 4).lower(),
                "aliases": "",
                "notes": "synthetic",
            }
        )
    for i in range(d.unreliable_outlets):
        rows.append(
            {
                "outlet": f"adevar{chr(97 + i)}.com",
                "group": "unreliable",
                "agency": "false",
                "mbfc_rating": "",
                "corroborated_by": "synthetic report" if i in (1, 2, 5) else "",
                "non_news": str(i == d.unreliable_outlets - 1).lower(),
                "crawl_dated": "false",
                "aliases": "",
                "notes": "synthetic",
            }
        )
    return pd.DataFrame(rows)


def make_tables(d: SyntheticDesign = SyntheticDesign()) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(d.seed)
    reg = make_registry(d)
    cats = _categories()
    macro_ids = list(cats)
    unreliable = reg.loc[reg["group"] == "unreliable", "outlet"].tolist()
    storyteller, justice_outlet, mainstream = unreliable[0], unreliable[1], unreliable[3]
    articles, annotated_ids = [], []
    for _, o in reg.iterrows():
        outlet, group = o["outlet"], o["group"]
        is_u = group == "unreliable"
        own = list(rng.choice(SHARED, 6, replace=False))
        words_of = RELIABLE_WORDS if (not is_u or outlet == mainstream) else UNRELIABLE_WORDS
        pool = SHARED * 2 + own * 4 + list(rng.choice(words_of, 3, replace=False))
        exclaim = 0.0 if (not is_u or outlet == mainstream) else float(rng.uniform(0.15, 0.6))
        n = int(rng.integers(*d.articles))
        quota = d.annotated_per_outlet * (3 if outlet == justice_outlet else 1)
        n = max(n, quota)
        for j in range(n):
            length = int(rng.integers(300, 900)) if outlet == storyteller else int(rng.integers(60, 300))
            words = list(rng.choice(pool, length))
            if is_u and outlet != mainstream:
                words += list(rng.choice(SECOND, int(rng.integers(0, 4))))
            if outlet == storyteller:
                words += list(rng.choice(FIRST, int(rng.integers(5, 15))))
            rng.shuffle(words)
            sentences = [" ".join(words[k : k + 12]) for k in range(0, len(words), 12)]
            end = "!" if rng.random() < exclaim else "."
            text = " ".join(s[:1].upper() + s[1:] + (end if k % 3 == 0 else ".") for k, s in enumerate(sentences))
            text += f" Semnătura {outlet.split('.')[0]} redacția."
            day = date(2026, 1, 1) + timedelta(days=int(rng.integers(0, 270)))
            articles.append(
                {
                    "article_id": f"https://{outlet}/articol-{j}",
                    "outlet": outlet,
                    "title": ("ȘOC! " if is_u and rng.random() < 0.2 else "") + f"Titlu {j} {own[0]}",
                    "text": text,
                    "word_count": len(text.split()),
                    "published_date": day.isoformat(),
                    "date_source": "meta",
                    "group": group,
                }
            )
            if j < quota:
                annotated_ids.append(len(articles) - 1)
    art = pd.DataFrame(articles)
    sub = art.iloc[annotated_ids][["article_id", "outlet", "word_count", "group"]].reset_index(drop=True)
    _reserved_draws(rng, len(sub))

    passages, mentions = [], {"e4b": [], "model_b": [], "model_c": []}
    relations = []
    pid = 0
    for _, a in sub.iterrows():
        is_u = a["group"] == "unreliable"
        weights = np.ones(len(macro_ids))
        weights[macro_ids.index("IDENTITY_VALUES")] = 1.8 if is_u else 0.15
        if a["outlet"] == justice_outlet:
            weights[macro_ids.index("JUSTICE_ORDER")] = 60
        weights = weights / weights.sum()
        outlet_neg = 0.25 + (0.06 if is_u else 0) + rng.normal(0, 0.05)
        for _ in range(int(rng.integers(1, 4))):
            pid += 1
            p_id = f"p{pid:06d}"
            macro = macro_ids[rng.choice(len(macro_ids), p=weights)]
            suggested = rng.choice(cats[macro])
            passages.append(
                {
                    "passage_id": p_id,
                    "article_id": a["article_id"],
                    "outlet": a["outlet"],
                    "suggested_categories": suggested,
                    "group": a["group"],
                    "text": f"Pasaj despre {suggested.lower()} din {a['outlet']}.",
                }
            )
            for _ in range(int(rng.integers(0, 5))):
                cat = rng.choice(cats[macro]) if rng.random() < 0.8 else rng.choice(sum(cats.values(), []))
                pol = (
                    "negative" if rng.random() < np.clip(outlet_neg, 0.02, 0.9) else rng.choice(["positive", "neutral"])
                )
                target = str(rng.choice(TARGETS))
                base = {"passage_id": p_id, "article_id": a["article_id"], "outlet": a["outlet"], "group": a["group"]}
                mentions["e4b"].append({**base, "category": cat, "polarity": pol, "target": target})
                _reserved_draws(rng)
                for src, flip, extra_neg in (("model_b", 0.25, 0.35), ("model_c", 0.3, 0.25)):
                    if rng.random() < 0.85:
                        c2 = cat if rng.random() > flip else rng.choice(sum(cats.values(), []))
                        p2 = "negative" if (pol == "negative" or rng.random() < extra_neg) else pol
                        mentions[src].append({**base, "category": c2, "polarity": p2, "target": target})
                if rng.random() < 0.4:
                    relations.append(
                        {
                            "passage_id": p_id,
                            "article_id": a["article_id"],
                            "outlet": a["outlet"],
                            "relation_type": str(rng.choice(RELATIONS)),
                            "group": a["group"],
                        }
                    )
    from rona_outlets.analyses.classification import assign_outlets

    split = {}
    for g in ("reliable", "unreliable"):
        split.update(assign_outlets(art.loc[art["group"] == g, "outlet"].value_counts(), 13))
    tables = {
        "outlets": reg,
        "articles": art,
        "passages": pd.DataFrame(passages),
        "relations_e4b": pd.DataFrame(relations),
        "splits": pd.DataFrame(sorted(split.items()), columns=["outlet", "split"]),
    }
    for src, rows in mentions.items():
        tables[f"mentions_{src}"] = pd.DataFrame(rows)
    return tables


def write_project(out: str | Path, design: SyntheticDesign = SyntheticDesign(), fast: bool = True) -> Path:
    """A complete project folder: config/ (settings, registry, taxonomy) and data/."""
    out = Path(out)
    (out / "config").mkdir(parents=True, exist_ok=True)
    (out / "data").mkdir(parents=True, exist_ok=True)
    tables = make_tables(design)
    tables.pop("outlets").to_csv(out / "config" / "outlets.csv", index=False)
    for name, df in tables.items():
        df.to_csv(out / "data" / f"{name}.csv", index=False, encoding="utf-8")
    for f in ("macro_categories.json", "taxonomy.json"):
        shutil.copy(REPO_ROOT / "config" / f, out / "config" / f)
    reg = pd.read_csv(out / "config" / "outlets.csv", dtype=str, keep_default_na=False)
    story = reg.loc[reg["group"] == "unreliable", "outlet"].iloc[0]
    overrides = {
        ("models", "primary"): '"e4b"',
        ("paths", "other_split"): '""',
        ("models.names", "gemma4_31b"): None,
        ("models.names", "qwen36_27b"): None,
    }
    if fast:
        overrides.update({**FAST, **FAST_CALIBRATION})
    settings = override_toml((REPO_ROOT / "config" / "default.toml").read_text(encoding="utf-8"), overrides)
    settings = settings.replace('"secretele.com"', f'"{story}"').replace(
        'e4b = "Gemma 4 E4B"', 'e4b = "Gemma 4 E4B"\nmodel_b = "Model B"\nmodel_c = "Model C"'
    )
    path = out / "config" / "settings.toml"
    path.write_text("# synthetic demo project written by rona_outlets.synthetic\n" + settings, encoding="utf-8")
    return path


def override_toml(text: str, values: dict[tuple[str, str], str | None]) -> str:
    section, out = "", []
    for line in text.splitlines():
        head = re.match(r"^\s*\[+([^\]]+)\]+", line)
        if head:
            section = head.group(1).strip()
        m = re.match(r"^(\s*)([A-Za-z0-9_]+)(\s*=\s*)([^#]*?)(\s*#.*)?$", line)
        if m and (section, m.group(2)) in values:
            v = values[(section, m.group(2))]
            if v is None:
                continue
            line = f"{m.group(1)}{m.group(2)}{m.group(3)}{v}{m.group(5) or ''}"
        out.append(line)
    return "\n".join(out) + "\n"
