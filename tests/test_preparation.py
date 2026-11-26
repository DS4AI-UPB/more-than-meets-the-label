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


def test_sentence_boilerplate_removes_a_repeated_notice_inside_a_changing_paragraph():
    from rona_outlets.corpus.cleaning import clean_text
    from rona_outlets.corpus.textrules import sentence_key

    notice = "Toate informatiile publicate pe acest site sunt protejate de lege. Detalii in sectiunea Conditii de utilizare."
    text = "Guvernul a aprobat bugetul pe anul viitor dupa o lunga dezbatere.\nRedactor: Ana Pop. " + notice
    keys = {sentence_key(x) for x in ("Toate informatiile publicate pe acest site sunt protejate de lege.",
                                      "Detalii in sectiunea Conditii de utilizare.")}  # fmt: skip
    out, removed = clean_text(text, "", set(), keys)
    assert out == "Guvernul a aprobat bugetul pe anul viitor dupa o lunga dezbatere.\nRedactor: Ana Pop."
    assert len(removed) == 2
    assert clean_text(text, "", set())[0] == text  # off: unchanged


def test_drop_sentences_keeps_a_paragraph_that_loses_nothing_unchanged():
    from rona_outlets.corpus.cleaning import _drop_sentences, clean_text
    from rona_outlets.corpus.textrules import sentence_key

    notice = "Toate drepturile asupra acestui material sunt rezervate agentiei."
    keys = {sentence_key(notice)}
    paragraph = "Primarul a vorbit\xa0despre buget.  Consilierii au votat\tproiectul nou ieri seara."
    out, removed = _drop_sentences(paragraph, keys)
    assert out is paragraph and removed == []  # same object: no-break space, double space and tab are kept
    text = paragraph + "\nRedactor: Ana Pop. " + notice
    cleaned, removed = clean_text(text, "", set(), keys)
    assert cleaned == paragraph + "\nRedactor: Ana Pop."
    assert removed == [notice]


def test_removed_sentences_are_counted_only_in_kept_paragraphs():
    from rona_outlets.corpus.cleaning import _clean
    from rona_outlets.corpus.textrules import sentence_key

    notice = "Toate drepturile asupra acestui material sunt rezervate agentiei."
    one_sentence_boilerplate = "Urmariti stirile noastre pe toate retelele sociale in fiecare zi."
    text = f"{one_sentence_boilerplate}\nGuvernul a aprobat bugetul.\nRedactor: Ana Pop. {notice}"
    paragraph_bp = set(paragraph_keys(one_sentence_boilerplate))
    sentence_bp = {sentence_key(notice), sentence_key(one_sentence_boilerplate)}
    out, removed, sentences = _clean(text, "", paragraph_bp, sentence_bp)
    assert out == "Guvernul a aprobat bugetul.\nRedactor: Ana Pop."
    assert removed == [one_sentence_boilerplate]  # removed as a paragraph, not counted again as a sentence
    assert sentences == [notice]


def test_a_sentence_repeated_in_removed_teasers_stays_where_it_is_content(tmp_path):
    """context.ro: a sentence of an investigation is repeated in a teaser paragraph (removed as paragraph boilerplate)
    in many articles; it is not sentence boilerplate, so the investigation itself keeps it. A notice repeated after a
    changing editor credit is still removed everywhere."""
    from rona_outlets.config import CleaningSettings

    key = "Ministerul a refuzat sa comenteze rezultatele anchetei publicate de redactia noastra."
    notice = "Toate drepturile asupra acestui material sunt rezervate redactiei."
    teaser = f"Cititorii pot gasi ancheta completa. {key}"

    def tok(i: int) -> str:  # a word unique to article i (digits do not count in the boilerplate keys)
        return "cod" + "".join(chr(97 + int(d)) for d in f"{i:03d}")

    rows = []
    for i in range(30):
        paragraphs = [f"Primarul {tok(i)} a vorbit azi.", f"Consilierul {tok(i)} a votat ieri."]
        if i == 0:
            paragraphs.append(f"Ancheta {tok(i)} arata datele. {key} Raspunsul a venit tarziu.")
        elif i <= 25:
            paragraphs.append(teaser)
        paragraphs.append(f"Redactor: {tok(i)}. {notice}")
        rows.append({"URL": f"https://exemplu.ro/{i}", "Domain": "exemplu.ro", "Label": "real",
                     "Title": f"Titlul {tok(i)}", "Published Date": "2026-03-01", "Date Source": "meta",
                     "Author": "", "Word Count": "", "Text Hash": "", "Fetch Method": "http",
                     "Text": "\n".join(paragraphs)})  # fmt: skip
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.DataFrame(rows).to_csv(raw / "articles_2026.csv", index=False)
    s = CleaningSettings(min_words=5, min_docs=5, sentence_boilerplate=True, sentence_min_share=0.10,
                         sentence_min_docs=5)  # fmt: skip
    stats = clean(raw, tmp_path / "articles.csv", tmp_path / "cleaning", s)
    texts = pd.read_csv(tmp_path / "articles.csv", dtype=str, keep_default_na=False).set_index("article_id")["text"]
    assert key in texts["https://exemplu.ro/0"]  # content, not boilerplate
    assert not any(notice in t for t in texts)  # the notice is removed from every article
    assert not any(key in t for a, t in texts.items() if a != "https://exemplu.ro/0")  # teasers removed whole
    assert stats["exemplu.ro"]["sentences_removed"] == 30  # one notice per article, nothing counted twice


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
