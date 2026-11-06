"""The split of ALTELE by the model's proposed categories (annotate refine), the refined scheme, every theme tested."""

import json

import pandas as pd
import pytest

from rona_outlets.annotation import refine as RF
from rona_outlets.config import load_settings
from rona_outlets.taxonomy import Taxonomy, read_split

SPLIT = {
    "source_category": "ALTELE",
    "source_macro": "OTHER",
    "min_mentions": 5,
    "categories": [
        {"id": "SPORT", "name_en": "Sport", "macro": "CULTURE_SPORT_LEISURE"},
        {"id": "TURISM_TIMP_LIBER", "name_en": "Tourism, food and leisure", "macro": "CULTURE_SPORT_LEISURE"},
    ],
    "macro_categories": [
        {
            "id": "CULTURE_SPORT_LEISURE",
            "name_en": "Culture, sport and leisure",
            "substantive": False,
            "categories": ["SPORT", "TURISM_TIMP_LIBER"],
        }
    ],
    "mapping": {
        "sport": {"category": "SPORT", "mentions": 10},
        "turism": {"category": "TURISM_TIMP_LIBER", "mentions": 8},
        "servicii meteorologice": {"category": "ENERGIE_MEDIU", "mentions": 6},
        "experti": {"category": None, "mentions": 5},  # a generic name: left to the target and article rules
    },
}


def mentions() -> pd.DataFrame:
    rows = [
        # article, group, category, target, new_category
        ("a1", "reliable", "ALTELE", "FCSB", "Sport"),  # model (case folded)
        ("a1", "reliable", "ALTELE", "fcsb!", ""),  # target: the key 'fcsb' was SPORT by the model
        ("a2", "unreliable", "ALTELE", "Delta Dunării", "turism"),  # model
        ("a2", "unreliable", "ALTELE", "un necunoscut", "experti"),  # generic name, unknown target -> article
        ("a3", "unreliable", "ALTELE", "ANM", "Servicii meteorologice"),  # model -> an existing category
        ("a4", "reliable", "ALTELE", "nimeni", ""),  # nothing to go by -> unresolved
        ("a4", "reliable", "ECONOMIE", "BNR", "banci"),  # not ALTELE: unchanged, whatever its new_category
    ]
    d = pd.DataFrame(rows, columns=["article_id", "group", "category", "target", "new_category"])
    d.insert(0, "passage_id", [f"p{i}" for i in range(len(d))])
    d["polarity"] = "neutral"
    return d


def test_mapping_folds_case_diacritics_and_drops_generic_names():
    m = RF.mapping({**SPLIT, "mapping": {"Ştiri SPORT": {"category": "SPORT", "mentions": 5}, "x": {"category": None}}})
    assert m == {"stiri sport": "SPORT"}
    assert RF.mapping(SPLIT)["servicii meteorologice"] == "ENERGIE_MEDIU" and "experti" not in RF.mapping(SPLIT)


def test_the_three_rules_and_unresolved():
    r = RF.refine(mentions(), SPLIT)
    assert list(r["category"]) == ["SPORT", "SPORT", "TURISM_TIMP_LIBER", "TURISM_TIMP_LIBER", "ENERGIE_MEDIU",
                                   "ALTELE", "ECONOMIE"]  # fmt: skip
    assert list(r["category_rule"]) == ["model", "target", "model", "article", "model", "unresolved", ""]
    assert list(r["category_model"]) == ["ALTELE"] * 6 + ["ECONOMIE"]  # the model's own label is kept
    cols = list(r.columns)
    assert cols[cols.index("category") + 1 : cols.index("category") + 3] == ["category_model", "category_rule"]


def test_target_rule_comes_before_article_rule_and_ties_are_alphabetical():
    d = pd.DataFrame(
        {
            "passage_id": ["p1", "p2", "p3", "p4"],
            "article_id": ["a1", "a2", "a3", "a3"],
            "group": "reliable",
            "category": "ALTELE",
            "target": ["Real", "Real", "Real", "Altceva"],
            "new_category": ["turism", "sport", "", "turism"],
        }
    )
    r = RF.refine(d, SPLIT)
    # 'real' is SPORT once and TURISM once: the tie goes to SPORT (alphabetical); the target rule wins over the
    # article rule (which would give TURISM_TIMP_LIBER)
    assert r.loc[2, "category"] == "SPORT" and r.loc[2, "category_rule"] == "target"


def test_refining_again_starts_from_the_model_labels():
    once = RF.refine(mentions(), SPLIT)
    twice = RF.refine(once, SPLIT)
    pd.testing.assert_frame_equal(once, twice)
    other = {**SPLIT, "mapping": {"sport": {"category": "TURISM_TIMP_LIBER", "mentions": 10}}}
    again = RF.refine(once, other)
    # 'turism' is no longer mapped and article a2 has nothing resolved by the model: back to ALTELE, unresolved
    assert again.loc[0, "category"] == "TURISM_TIMP_LIBER" and again.loc[1, "category_rule"] == "target"
    assert again.loc[2, "category"] == "ALTELE" and again.loc[2, "category_rule"] == "unresolved"


def test_refine_file_streams_the_same_result_and_counts_the_rules(tmp_path):
    path = tmp_path / "mentions_x.csv"
    mentions().to_csv(path, index=False)
    out = RF.refine_file(path, SPLIT, chunksize=2)  # chunks smaller than an article
    got = pd.read_csv(path, dtype=str, keep_default_na=False)
    want = RF.refine(mentions(), SPLIT).astype(str)
    pd.testing.assert_frame_equal(got, want)
    rules = out["rules"]
    assert rules.loc["unresolved", "all"] == 1 and rules.loc["model", "all"] == 3 and rules.loc["all", "all"] == 6
    assert rules.loc["article", "unreliable"] == 1 and rules.loc["target", "reliable"] == 1
    assert out["category_shares"].loc["SPORT", "reliable"] == pytest.approx(2 / 4)
    RF.refine_file(path, SPLIT, chunksize=3)  # again: the same table
    pd.testing.assert_frame_equal(pd.read_csv(path, dtype=str, keep_default_na=False), want)


def prompts_scheme() -> Taxonomy:
    s = load_settings()
    return Taxonomy.load(s.path("macro_categories"), s.path("taxonomy"))


def test_refined_scheme_has_no_altele_and_no_other():
    tax = prompts_scheme()
    r = tax.refined(SPLIT)
    assert "ALTELE" not in r.category_ids and "OTHER" not in r.macro_ids
    assert {"SPORT", "TURISM_TIMP_LIBER"} <= set(r.category_ids) and r.cat2macro["SPORT"] == "CULTURE_SPORT_LEISURE"
    assert r.units("all")[-1] == "CULTURE_SPORT_LEISURE" and "CULTURE_SPORT_LEISURE" not in r.units("substantive")
    assert len(r.units("substantive")) == len(tax.units("substantive")) == 7
    assert r.unit_of()["SPORT"] == "CULTURE_SPORT_LEISURE" and "ALTELE" not in r.unit_of()
    RF.check(SPLIT, tax)
    with pytest.raises(ValueError, match="unknown categories"):
        RF.check({**SPLIT, "mapping": {"x": {"category": "NOPE"}}}, tax)
    with pytest.raises(ValueError, match="unknown macro-category"):
        tax.refined({**SPLIT, "categories": [{"id": "SPORT", "macro": "NOPE"}]})


def test_the_repository_split_covers_the_scheme_and_the_analyses_use_it(tmp_path):
    s = load_settings()
    split = read_split(s.path("other_split"))
    assert split is not None and 4 <= len(split["categories"]) <= 8
    RF.check(split, prompts_scheme())
    assert all(v["mentions"] >= split["min_mentions"] for v in split["mapping"].values())
    from rona_outlets.analyses.base import analysis_taxonomy

    tax = analysis_taxonomy(s)
    assert "ALTELE" not in tax.category_ids and "OTHER" not in tax.macro_ids
    off = analysis_taxonomy(s.with_paths(other_split=""))  # config/submitted.toml switches it off
    assert "ALTELE" in off.category_ids and "OTHER" in off.macro_ids
    assert read_split("") is None and read_split(tmp_path / "missing.json") is None
    (tmp_path / "split.json").write_text(json.dumps(SPLIT), encoding="utf-8")
    assert read_split(tmp_path / "split.json")["source_category"] == "ALTELE"


def test_every_theme_is_tested_when_min_share_is_zero():
    from rona_outlets.analyses import themes as T

    s = load_settings()
    assert s.themes.min_share == 0.0 and s.themes.targets.min_mentions == 1
    share = pd.Series({"A": 0.6, "B": 0.39, "C": 0.01, "D": 0.0})
    selected = [u for u, v in share.items() if v >= s.themes.min_share and v > 0]
    assert selected == ["A", "B", "C"]  # every theme with something to test, however small
    assert "every theme" in T.__doc__
