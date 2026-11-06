"""Cleaning and verification of the raw scraper files (synthetic raw project with planted defects)."""

from __future__ import annotations

import pandas as pd
import pytest

from rona_outlets.config import load_settings
from rona_outlets.corpus import verify
from rona_outlets.corpus.cleaning import clean
from rona_outlets.corpus.sentences import split_sentences
from rona_outlets.corpus.textrules import is_promo_or_caption, is_romanian, is_title_repeat, paragraph_keys
from rona_outlets.data.loaders import InputData
from rona_outlets.outlets import OutletRegistry
from rona_outlets.synthetic_raw import ENGLISH, write_raw_project


@pytest.fixture(scope="module")
def raw_project(tmp_path_factory):
    folder = tmp_path_factory.mktemp("raw")
    s = load_settings(write_raw_project(folder))
    reg = OutletRegistry.from_csv(s.path("outlets"))
    stats = clean(s.path("raw"), s.path("data") / "articles.csv", s.path("cleaning"), s.cleaning, set(reg.groups()))
    return s, reg, stats


def test_text_rules():
    assert is_romanian("Guvernul a anunțat că măsurile vor fi aplicate de anul viitor, potrivit surselor.")
    assert not is_romanian(ENGLISH)
    assert is_promo_or_caption("Citește și: alte știri") and is_promo_or_caption("Foto: arhivă")
    assert not is_promo_or_caption("Guvernul a anunțat ieri noi măsuri pentru județul Cluj.")
    assert is_title_repeat("Știrea zilei de la noi", "Știrea zilei de la noi")
    a, b = (
        paragraph_keys("Abonează-te la newsletter 12/09/2026"),
        paragraph_keys("Aboneaza-te la newsletter 01/01/2026"),
    )
    assert a == b  # digits, diacritics and punctuation do not matter


def test_sentences_keep_abbreviations_and_indices():
    s = split_sentences("Dl. Popescu a venit. Prof. Ionescu a plecat!\nAl doilea paragraf are o frază.")
    assert [x.text for x in s] == ["Dl. Popescu a venit.", "Prof. Ionescu a plecat!", "Al doilea paragraf are o frază."]
    assert [x.idx for x in s] == [0, 1, 2] and [x.paragraph for x in s] == [0, 0, 1]


def test_cleaning_removes_the_planted_defects(raw_project):
    s, reg, stats = raw_project
    a = InputData(s.path("data"), reg).articles()  # follows the data contract, groups agree with the registry
    per = pd.read_csv(s.path("cleaning") / "per_outlet.csv").set_index("outlet")
    assert per.loc[list(reg.groups()), "dropped_not_romanian"].min() == 1  # one English article per outlet
    assert per.loc[list(reg.groups()), "dropped_duplicate_url"].min() == 1
    assert per.loc[list(reg.groups()), "dropped_no_text"].min() == 1
    assert per["dropped_label_conflict"].sum() == 2  # agency text and its unreliable copy, both dropped
    assert per.loc["necunoscut.ro", "kept"] == 0 and "necunoscut.ro" not in set(a["outlet"])
    assert not a["text"].str.contains("Abonează-te la newsletterul").any()
    assert not a["text"].str.contains("Citește și").any() and not a["text"].str.contains("Foto: arhivă").any()
    assert (a["word_count"] >= s.cleaning.min_words).all()
    assert a["article_id"].is_unique and a["text_hash"].is_unique
    assert (s.path("cleaning") / "report.txt").exists() and (s.path("cleaning") / "cleaning.json").exists()


def test_cleaning_reuses_pass_one(raw_project, caplog):
    s, reg, _ = raw_project
    out = s.path("cleaning") / "again.csv"
    with caplog.at_level("INFO"):
        clean(s.path("raw"), out, s.path("cleaning"), s.cleaning, set(reg.groups()))
    assert "reusing" in caplog.text
    pd.testing.assert_frame_equal(pd.read_csv(out), pd.read_csv(s.path("data") / "articles.csv"))
    out.unlink()


def test_verify_reports_warnings_not_errors(raw_project):
    s, _, _ = raw_project
    rep = verify.run(s)
    checks = {(f.level, f.check) for f in rep.findings}
    assert rep.status == "warnings", rep.markdown()
    assert ("warning", "registry") in checks  # the outlet that is not in the registry
    assert ("warning", "dates") in checks  # a date outside the period
    assert ("info", "provenance") in checks
    assert (s.path("cleaning") / "verification.md").exists()


def test_verify_catches_a_relabelled_outlet_and_a_stale_corpus(raw_project, tmp_path):
    s, _, _ = raw_project
    raw = pd.read_csv(s.path("raw") / "articles_2026.csv", dtype=str, keep_default_na=False)
    outlet = raw["Domain"].iloc[0]
    raw.loc[raw["Domain"] == outlet, "Label"] = "fake" if raw["Label"].iloc[0] == "real" else "real"
    other = s.with_paths(raw=tmp_path)
    raw.to_csv(tmp_path / "articles_2026.csv", index=False)
    rep = verify.run(other)
    errors = [f for f in rep.findings if f.level == "error"]
    assert any(f.check == "labels" for f in errors)
    assert any(f.check == "provenance" for f in errors)  # the corpus was cleaned from other raw files
