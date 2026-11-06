"""Chunks made only of dots must not stop the sentence splitter.

On fep, 39 of the 52 annotation shards of the 1.3 GB crawl stopped with an IndexError in `_is_abbreviation`
on such chunks ("...", ". . ." between quotes, ellipses at the start of a paragraph).
"""

import pytest

from rona_outlets.corpus.sentences import _is_abbreviation, split_sentences


@pytest.mark.parametrize("chunk", [".", "...", "....", " ... ", ". . .", ""])
def test_dot_only_chunks_are_not_abbreviations(chunk):
    assert _is_abbreviation(chunk) is False


@pytest.mark.parametrize(
    "text",
    [
        "... Ministrul a declarat ieri că bugetul crește.",
        "Primul paragraf.\n\n...\n\nAl doilea paragraf.",
        "El a spus: . . . Apoi a plecat.",
        "Așteptăm ... Rezultatul vine mâine.",
        ". Începe cu un punct.",
        "...",
        ". . .",
    ],
)
def test_texts_with_dot_runs_are_split(text):
    sentences = split_sentences(text)
    joined = " ".join(s.text for s in sentences)
    for word in text.replace(".", " ").split():
        assert word in joined  # nothing is lost


def test_abbreviations_still_hold():
    assert _is_abbreviation("Conform art.")
    assert _is_abbreviation("I.")
    assert [s.text for s in split_sentences("Conform art. 5 din lege, plata e obligatorie. Apoi urmează.")] == [
        "Conform art. 5 din lege, plata e obligatorie.",
        "Apoi urmează.",
    ]
