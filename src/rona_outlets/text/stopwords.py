"""Romanian function words for the topic models and the topic labels, without diacritics (compare folded tokens)."""

from __future__ import annotations

import re

from rona_outlets.text.normalize import normalize_cedilla, strip_diacritics

STOPWORDS_RO = frozenset(
    """
acea aceasta aceea acei aceia acel acela acele acelea acest acesta aceste acestea acestei acestia acestui acestuia
acolo acum adica afirmat ai aia aibe aici al ala ale alea alt alta altceva altcineva alte altfel alti altii altul am
an ani anul anului anume apoi aprilie ar arata are as asa asta astazi astea astfel asupra atare atat atata atatea
atatia ati atit atita atitea atitia atunci au august avea avem aveti avut azi ba bine ca cam cand care careia carora
caruia cat catre ce cea ceea cei ceilalti cel cele celor ceva chiar cine cineva cit cita cite citeva citi citiva cu
cui cum cumva da daca dar dat de deasupra decembrie deci decit declarat degraba deja deoarece departe desi despre
din dintr dintre doar duminica dupa ea ei el ele era este eu exact explicat fara fata februarie fi fie fiecare fii
fim fiti fiu foarte fost frumos fusese ianuarie iar ii il imi in inainte inapoi inca incit insa intr intre isi iti
iulie iunie joi la le li lor lui luni mai mare marti martie mea mei mele mereu meu mi mie miercuri mine mod mult
multa multe multi ne nici niciodata nimeni nimic niste noi noiembrie nostri nostru noua nu numai o octombrie ora ore
oricare orice oricine oricum pai parca pe pentru peste pina plus poate pot potrivit prea precizat prin printr sa sai
sale sambata sau se septembrie si sint sintem sinteti spre spus sub sunt suntem sunteti sus ta tale te ti tine toata
toate tocmai tot toti totul totusi transmis tu tuturor un una unde unei unele uneori unii unor unui unul va vi
vineri voi vom vor vreo vreun zi zice
""".split()
)
MONTHS_DAYS = frozenset(
    "ianuarie februarie martie aprilie mai iunie iulie august septembrie octombrie noiembrie decembrie "
    "luni marti miercuri joi vineri sambata duminica".split()
)
FUNCTION_WORDS = (STOPWORDS_RO - MONTHS_DAYS) | {"mai"}
_TOKEN = re.compile(r"[^\W\d_]{3,}")
_WORD = re.compile(r"[^\W\d_]+")


def content_tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(normalize_cedilla(text).lower()) if strip_diacritics(t) not in STOPWORDS_RO]


def folded_words(text: str) -> list[str]:
    return [strip_diacritics(t) for t in _WORD.findall(normalize_cedilla(text).lower())]


def content_text(text: str) -> str:
    return " ".join(t for t in folded_words(text) if len(t) >= 3 and t not in STOPWORDS_RO)


def function_text(text: str) -> str:
    return " ".join(t for t in folded_words(text) if t in FUNCTION_WORDS)
