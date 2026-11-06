"""Shortcut masking, and the step from mentions to outlet-level counts."""

import numpy as np
import pandas as pd

from rona_outlets.analyses import units as U
from rona_outlets.analyses.classification import assign_outlets, variant_texts
from rona_outlets.config import Specification, load_settings
from rona_outlets.taxonomy import Taxonomy
from rona_outlets.text.masking import find_outlet_names, mask_capitalized, mask_outlet_names, outlet_name
from rona_outlets.text.normalize import normalize_cedilla, strip_diacritics


def test_outlet_names_are_masked_but_ordinary_words_stay():
    assert outlet_name("romania.europalibera.org") == "europalibera" and outlet_name("www.digi24.ro") == "digi24"
    doms = ["ziare.com", "libertatea.ro", "digi24.ro", "hotnews.ro", "romania.europalibera.org", "news.ro"]
    out = mask_outlet_names(
        pd.Series(
            [
                "Potrivit Libertatea, ziare și criterii noi. Libertatea presei contează.",
                "Digi24 anunță, iar HOTNEWS.ro scrie; vezi ziare.com și News.ro, nu Sky News.",
                "In Romania, europalibera.org a scris.",
            ]
        ),
        doms,
    ).tolist()
    assert out[0].startswith("Potrivit  SITENAME ,") and " ziare și criterii " in out[0]
    assert "Libertatea presei" in out[0]
    assert "Digi24" not in out[1] and "HOTNEWS" not in out[1] and "ziare.com" not in out[1] and "News.ro" not in out[1]
    assert "Sky News" in out[1]
    assert "Romania" in out[2] and "europalibera" not in out[2]


def test_every_masked_variant_removes_one_more_shortcut():
    texts = pd.Series(["Sursa: hotnews.ro. Primarul din Pitești a declarat pentru HotNews că totul e bine."])
    ent = variant_texts(texts, ["hotnews.ro"], "entities").iloc[0]
    assert "hotnews" not in ent.lower() and "SITENAME" in ent and "Pitești" not in ent and "ENT" in ent
    assert variant_texts(texts, ["hotnews.ro"], "plain").iloc[0] == texts.iloc[0]
    assert "Pitesti" in variant_texts(texts, ["hotnews.ro"], "normalized").iloc[0]  # diacritics removed
    assert strip_diacritics("ăâîșț") == "aaist" and normalize_cedilla("şţ") == "șț"
    assert mask_capitalized("Ion a venit. Apoi Maria a plecat") == "Ion a venit. Apoi ENT a plecat"


def test_titles_naming_their_outlet_are_found():
    found = find_outlet_names(
        pd.Series(["Guvernul a decis - HotNews.ro", "Știri | Digi 24", "Nimic aici"]),
        ["hotnews.ro", "digi24.ro"],
        {"digi24.ro": ["Digi 24"]},
    )
    assert found.tolist() == ["hotnews.ro", "digi24.ro", ""]


def test_split_assignment_rule_puts_small_outlets_in_dev_and_test():
    sizes = pd.Series({"a": 1000, "b": 500, "c": 200, "d": 50, "e": 10})
    split = assign_outlets(sizes, 13)
    assert split["e"] == "test" and split["d"] == "dev" and split["a"] == "train"


def _tax():
    s = load_settings()
    return Taxonomy.load(s.path("macro_categories"), s.path("taxonomy"))


def test_dominant_unit_ties_and_fallback():
    tax = _tax()
    m = pd.DataFrame(
        {
            "passage_id": ["p1", "p1", "p2", "p3"],
            "article_id": ["a1", "a1", "a2", "a3"],
            "outlet": ["x.ro"] * 4,
            "group": ["reliable"] * 4,
            "category": ["ECONOMIE", "GUVERNARE", "SANATATE", "ALTELE"],
            "polarity": ["negative"] * 4,
        }
    )
    passages = pd.DataFrame(
        {
            "passage_id": ["p1", "p2", "p3", "p4", "p5"],
            "article_id": ["a1", "a2", "a3", "a4", "a5"],
            "outlet": ["x.ro"] * 5,
            "group": ["reliable"] * 5,
            "suggested_categories": ["", "", "", "RELIGIE_VALORI;ECONOMIE", ""],
        }
    )
    spec = Specification("t", macros="all", fallback_to_suggested=True)
    units = U.reporting_units(tax, spec)
    mm = U.with_units(m, tax, spec)
    art = U.article_units(mm, units, passages, True, tax.unit_of()).set_index("article_id")
    assert art.loc["a1", "unit"] == "POLITICS"  # tie between ECONOMY and POLITICS: table order
    assert art.loc["a4", "unit"] == "IDENTITY_VALUES"  # no mention: first suggested category
    assert "a5" not in art.index  # neither mentions nor suggestions
    strict = Specification("s", macros="substantive")
    art2 = U.article_units(U.with_units(m, tax, strict), U.reporting_units(tax, strict))
    assert set(art2["article_id"]) == {"a1", "a2"}  # only-OTHER and mention-less articles drop out


def test_outlet_counts():
    art = pd.DataFrame(
        {
            "article_id": list("abcde"),
            "outlet": ["x", "x", "y", "y", "y"],
            "group": ["reliable", "reliable", "unreliable", "unreliable", "unreliable"],
            "unit": ["ECONOMY", "POLITICS", "ECONOMY", "ECONOMY", "OTHER"],
        }
    )
    c = U.article_counts(art, "ECONOMY").set_index("outlet")
    assert c.loc["x", "k"] == 1 and c.loc["x", "n"] == 2 and c.loc["y", "k"] == 2 and c.loc["y", "n"] == 3
    oc = U.counts(c.reset_index(), 3)
    assert list(oc.outlet) == ["y"] and np.array_equal(oc.is_b, [True])


def test_topic_and_style_texts_split_the_words():
    from rona_outlets.text.stopwords import content_text, function_text

    t = "Voi ce credeți despre asta?! Guvernul a anunțat în martie că nu va mai plăti pensiile."
    content, function = content_text(t).split(), function_text(t).split()
    assert not set(content) & set(function)  # no word in both
    assert "voi" in function and "guvernul" in content and "credeti" in content  # folded, no diacritics
    assert "martie" not in content + function  # month names date an article: in neither
