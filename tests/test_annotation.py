"""The annotation step: validation of model answers, the plan, sharded and resumable runs, the HTTP client, the
tables and the audit (synthetic raw project, rule-based stand-in and a mock vLLM server)."""

from __future__ import annotations

import socket
from collections import Counter

import pandas as pd
import pytest

from mock_vllm import State, serve  # tests/ is on sys.path (rootdir conftest)
from rona_outlets.annotation import aspects as A
from rona_outlets.annotation import audit
from rona_outlets.annotation import passages as P
from rona_outlets.annotation.client import LLMError, OpenAICompatClient
from rona_outlets.annotation.fake import RuleBasedModel
from rona_outlets.annotation.runner import parse_shard, run_shard
from rona_outlets.annotation.scope import PlanError, RunFolder, plan, shard_of
from rona_outlets.annotation.tables import build
from rona_outlets.config import load_settings
from rona_outlets.corpus.cleaning import clean
from rona_outlets.corpus.sentences import split_sentences
from rona_outlets.data.loaders import InputData
from rona_outlets.outlets import OutletRegistry
from rona_outlets.synthetic_raw import write_raw_project


@pytest.fixture(scope="module")
def planned(tmp_path_factory):
    folder = tmp_path_factory.mktemp("ann")
    s = load_settings(write_raw_project(folder))
    reg = OutletRegistry.from_csv(s.path("outlets"))
    clean(s.path("raw"), s.path("data") / "articles.csv", s.path("cleaning"), s.cleaning, set(reg.groups()))
    scope = plan(s)
    return s, reg, scope


# ------------------------------------------------------------------------------------------ validation
TEXT = (
    "Guvernul a anunțat ieri un plan nou pentru spitale. Ministrul a spus că planul este necesar. "
    "Opoziția a numit decizia „un dezastru pentru pacienți”. Medicii au cerut mai mulți bani pentru salarii. "
    "Reprezentanții sindicatelor au anunțat un protest pentru luna viitoare."
)


def test_passages_are_rebuilt_from_the_article():
    sentences = split_sentences(TEXT)
    window = sentences
    stats = Counter()
    items = [
        # evidence without diacritics and quotes, range drifted by two sentences
        {"evidence": "a numit decizia un dezastru pentru pacienti", "start": 4, "end": 4, "targets": ["decizia"],
         "categories": ["GUVERNARE", "INVENTATA"], "has_evaluation": True, "reason": "x"},
        {"evidence": "un citat care nu exista", "start": 0, "end": 1, "targets": [], "categories": [],
         "has_evaluation": True, "reason": "x"},
        {"evidence": "x", "start": "doi", "end": 1, "targets": [], "categories": [], "has_evaluation": True,
         "reason": "x"},
    ]  # fmt: skip
    out = P.validate(items, sentences, window, {"GUVERNARE"}, 300, 10, stats)
    assert len(out) == 1 and out[0].repaired and out[0].categories == ["GUVERNARE"]
    assert "dezastru" in out[0].text and out[0].text == " ".join(
        s.text for s in sentences[out[0].start : out[0].end + 1]
    )
    assert stats["dropped_evidence_not_found"] == 1 and stats["dropped_bad_range"] == 1 and stats["repaired"] == 1


def test_spans_are_found_whatever_the_model_did_to_them():
    assert A.locate(TEXT, "ministrul") == ("Ministrul", 52, 61)
    assert A.locate(TEXT, "UN DEZASTRU pentru pacienti")[0] == "un dezastru pentru pacienți"
    assert A.locate(TEXT, "NULL") == ("NULL", -1, -1)
    assert A.locate(TEXT, "Președintele") is None
    stats = Counter()
    data = {
        "aspects": [
            {"term": "decizia", "opinion": "un dezastru", "polarity": "negative", "category": "GUVERNARE"},
            {"term": "Guvernul", "opinion": "NULL", "polarity": "mixed", "category": "GUVERNARE"},
            {"term": "NULL", "opinion": "NULL", "polarity": "neutral", "category": "GUVERNARE"},
        ],
        "relations": [{"head": "Opoziția", "tail": "decizia", "phrase": "critică", "relation": "EVALUEAZA_NEGATIV"},
                      {"head": "Opoziția", "tail": "Opoziția", "phrase": "x", "relation": "EVALUEAZA_NEGATIV"}],
    }  # fmt: skip
    aspects, relations = A.validate(data, TEXT, {"GUVERNARE"}, {"EVALUEAZA_NEGATIV"}, stats)
    assert [a["aspect_term"] for a in aspects] == ["decizia"] and aspects[0]["opinion_term"] == "un dezastru"
    assert len(relations) == 1 and stats["relations_dropped_self"] == 1
    assert stats["aspects_dropped_bad_polarity"] == 1 and stats["aspects_dropped_empty"] == 1


def test_parse_shard():
    assert parse_shard("3/8") == (3, 8)
    for bad in ("8/8", "x", "1/0"):
        with pytest.raises(ValueError):
            parse_shard(bad)


# ---------------------------------------------------------------------------------------------- runs
def test_plan_is_kept_and_guards_the_instrument(planned, tmp_path):
    s, _, scope = planned
    assert scope["article_id"].is_unique and scope["random_control"].between(0, 1).all()
    assert 0.1 < scope["random_control"].mean() < 0.4  # random_control_share = 0.25 in the demo project
    with pytest.raises(PlanError):
        plan(s)  # an existing plan is never replaced silently
    from dataclasses import replace

    changed = replace(s, annotation=replace(s.annotation, max_tokens=999))
    with pytest.raises(PlanError, match="max_tokens"):
        run_shard(changed, RuleBasedModel(), 0, 2, limit=1)


def test_shards_resume_and_cover_the_plan(planned):
    s, reg, scope = planned
    folder = RunFolder.of(s)
    r1 = run_shard(s, RuleBasedModel(), 0, 2, limit=30)
    assert r1.done == 30 and r1.stopped == "limit"
    r2 = run_shard(s, RuleBasedModel(), 0, 2)  # resumes: the 30 are skipped
    in_shard = sum(shard_of(a, 2) == 0 for a in scope["article_id"])
    assert r2.todo == in_shard - 30 and r2.done == r2.todo
    r3 = run_shard(s, RuleBasedModel(), 1, 2)
    assert len(folder.done_ids()) == len(scope)
    r4 = run_shard(s, RuleBasedModel(), 0, 3)  # another shard count: nothing left
    assert r4.todo == 0 and r3.stopped == ""
    counts = build(s)
    data = InputData(s.path("data"), reg)
    p_all, p = data.passages(include_controls=True), data.passages()
    assert (p_all["selection"] == "random").any() and not (p["selection"] == "random").any()
    m_all, m = data.mentions("rules", include_controls=True), data.mentions("rules")
    assert len(m) < len(m_all) and set(m["passage_id"]) <= set(p["passage_id"])
    assert counts["annotated_rules.csv"] == len(scope)
    texts = data.passages(with_text=True)
    assert texts["text"].str.len().gt(0).all()
    rep = audit.run(s)
    assert rep.status in ("ok", "warnings") and not [f for f in rep.findings if f.level == "error"], rep.markdown()
    assert any(f.check == "text audit" and "reproduce" in f.message for f in rep.findings)


def test_audit_finds_a_tampered_output(planned, tmp_path):
    s, _, _ = planned
    folder = RunFolder.of(s)
    part = folder.part_files()[0]
    lines = part.read_text(encoding="utf-8").splitlines()
    i = next(k for k, line in enumerate(lines) if '"aspect_term"' in line)
    lines[i] = lines[i].replace('"aspect_start": ', '"aspect_start": 1', 1)
    backup = part.read_text(encoding="utf-8")
    part.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        rep = audit.run(s)
        assert any(f.level == "error" and f.check == "structure" for f in rep.findings)
    finally:
        part.write_text(backup, encoding="utf-8")


# ------------------------------------------------------------------------------------------ the client
def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_http_client_against_a_mock_server(planned):
    s, _, _ = planned
    from dataclasses import replace

    a = replace(s.annotation, model="google/gemma-4-31B-it", retries=3)
    port = _free_port()
    state = State(a.model, fail_every=3)
    server = serve(port, state)
    try:
        client = OpenAICompatClient(a, f"http://127.0.0.1:{port}/v1")
        info = client.check()
        assert info["version"] == "mock-0.0"
        reply = client.complete(
            P.build_prompt(
                "ARTICLE SENTENCES:\n{sentences}", split_sentences(TEXT), "", {"categories": []}, 5, 300, 40
            ),
            {},
            "passages",
        )  # noqa: E501
        assert reply.finish_reason == "stop" and '"passages"' in reply.text
        body = state.requests[-1]
        assert body["response_format"]["type"] == "json_schema" and body["temperature"] == 0.0
        assert body["chat_template_kwargs"] == {"enable_thinking": False} and body["seed"] == 13
        wrong = OpenAICompatClient(replace(a, model="another/model"), f"http://127.0.0.1:{port}/v1")
        with pytest.raises(LLMError, match="serves"):
            wrong.check()
    finally:
        server.shutdown()
    port = _free_port()
    server = serve(port, State(a.model, refuse_schema=True))
    try:
        with pytest.raises(LLMError, match="refused"):
            OpenAICompatClient(a, f"http://127.0.0.1:{port}/v1").check()
    finally:
        server.shutdown()


def test_unreachable_server_is_an_error_not_a_result(planned, tmp_path):
    s, _, _ = planned
    from dataclasses import replace

    a = replace(s.annotation, retries=1)
    with pytest.raises(LLMError):
        OpenAICompatClient(a, f"http://127.0.0.1:{_free_port()}/v1").complete("x", {}, "aspects")


def test_tables_have_the_contract_columns(planned):
    s, reg, _ = planned
    data = InputData(s.path("data"), reg)
    rel = data.relations("rules")
    assert {"relation_type", "head", "tail"} <= set(rel.columns) and len(rel)
    ann = data.annotated("rules")
    assert (ann["passages"] >= 0).all() and ann["article_id"].is_unique
    assert pd.read_csv(s.path("data") / "passages.csv").columns[0] == "passage_id"


def test_tables_leave_out_articles_dropped_from_the_corpus(planned, tmp_path):
    s, _, scope = planned
    if not RunFolder.of(s).done_ids():
        run_shard(s, RuleBasedModel(), 0, 1)
    articles = s.path("data") / "articles.csv"
    before = articles.read_bytes()
    corpus = pd.read_csv(articles, dtype=str, keep_default_na=False)
    dropped = set(scope["article_id"][:5])
    try:
        corpus[~corpus["article_id"].isin(dropped)].to_csv(articles, index=False)
        build(s, out_dir=tmp_path)
    finally:
        articles.write_bytes(before)
    for name in ("annotated_rules.csv", "mentions_rules.csv", "passages.csv"):
        ids = set(pd.read_csv(tmp_path / name, dtype=str)["article_id"])
        assert ids and not ids & dropped, name
    assert len(pd.read_csv(tmp_path / "annotated_rules.csv")) == len(scope) - len(dropped)


def test_a_second_model_rereads_the_same_passages(planned):
    """Table 6: another source re-reads (target extraction only) the passages the primary model selected."""
    s, reg, _ = planned
    from dataclasses import replace

    if not RunFolder.of(s).done_ids():
        run_shard(s, RuleBasedModel(), 0, 1)
        build(s)
    before = (s.path("data") / "passages.csv").read_bytes()
    second = replace(s, annotation=replace(s.annotation, source="rules_b", passages_from="rules", per_outlet=8))
    scope = plan(second)
    assert len(scope) <= 8 * scope["outlet"].nunique() and scope["random_control"].sum() == 0
    res = run_shard(second, RuleBasedModel(), 0, 1)
    assert res.done == len(scope) and res.errors == 0
    build(second)
    assert (s.path("data") / "passages.csv").read_bytes() == before  # the selecting model's table is kept
    data = InputData(s.path("data"), reg)
    m2 = data.mentions("rules_b", include_controls=True)
    assert set(m2["passage_id"]) <= set(data.passages(include_controls=True)["passage_id"])
    m1 = data.mentions("rules", include_controls=True)
    same = m1[m1["article_id"].isin(set(scope["article_id"]))]
    assert len(m2) == len(same)  # the same deterministic stand-in on the same passages: the same targets
    rep = audit.run(second)
    assert not [f for f in rep.findings if f.level == "error"], rep.markdown()
