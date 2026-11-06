"""Checks of the model outputs against the corpus and the plan."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from rona_outlets.annotation import aspects as A
from rona_outlets.annotation.annotator import Instrument
from rona_outlets.annotation.runner import load_texts
from rona_outlets.annotation.scope import PlanError, RunFolder
from rona_outlets.checks import Report
from rona_outlets.config import Settings
from rona_outlets.corpus.sentences import split_sentences
from rona_outlets.data import schema as S
from rona_outlets.utils.io import iter_jsonl


def _rate_table(c: dict[str, Counter], num: str, den: str) -> pd.DataFrame:
    rows = [
        {"group": g, num: v[num], den: v[den], "share": v[num] / v[den] if v[den] else float("nan")}
        for g, v in c.items()
    ]
    return pd.DataFrame(rows).sort_values("group").reset_index(drop=True)


def run(settings: Settings) -> Report:
    v = settings.verification
    folder = RunFolder.of(settings)
    rep = Report(f"Verification of the model outputs: {settings.annotation.source}")
    try:
        plan, scope = folder.plan(), folder.scope()
    except PlanError as exc:
        rep.error("plan", str(exc))
        return rep
    if plan["instrument"] != Instrument.from_settings(settings).identity:
        rep.warning("instrument", "the configured instrument differs from the one of the plan (settings changed?)")
    group_of = dict(zip(scope["article_id"], scope["group"]))
    in_scope = set(group_of)
    category_ids = {c["id"] for c in Instrument.from_settings(settings).taxonomy["categories"]}

    c: dict[str, Counter] = defaultdict(Counter)
    problems: Counter = Counter()
    examples: dict[str, str] = {}
    seen_records: Counter = Counter()
    passage_ids: set[str] = set()
    annotated: set[str] = set()
    for f in folder.part_files():
        for r in iter_jsonl(f):
            if r.get("status") == "ok":
                seen_records[r["article_id"]] += 1
    for r in folder.records():
        aid = r["article_id"]
        if aid not in in_scope:
            problems["record outside the plan"] += 1
            continue
        annotated.add(aid)
        g = group_of[aid]
        k = c[g]
        k["articles"] += 1
        sel = r.get("selection", {})
        k["windows"] += sel.get("windows", 0)
        k["windows_failed"] += sel.get("stats", {}).get("invalid_json", 0)
        k["windows_truncated"] += sum(x == "length" for x in sel.get("finish_reasons", []))
        llm = [p for p in r["passages"] if p.get("selection", "llm") == "llm"]
        k["no_passage"] += not llm
        k["controls"] += sum(p.get("selection") == "random" for p in r["passages"])
        for p in r["passages"]:
            k["passages"] += 1
            ext = p.get("extraction", {})
            k["passages_failed"] += ext.get("status") != "ok"
            k["passages_truncated"] += ext.get("finish_reason") == "length"
            if p["passage_id"] in passage_ids:
                problems["repeated passage id"] += 1
            passage_ids.add(p["passage_id"])
            text = p["text"]
            for a in p.get("aspects", []):
                k["mentions"] += 1
                if a["category"] not in category_ids:
                    problems["category outside the scheme"] += 1
                if a["polarity"] not in A.POLARITIES:
                    problems["polarity outside the scheme"] += 1
                for name in ("aspect", "opinion"):
                    s, e, term = a[f"{name}_start"], a[f"{name}_end"], a[f"{name}_term"]
                    if s >= 0 and text[s:e] != term:
                        problems[f"{name} span not at its offsets"] += 1
                        examples.setdefault(f"{name} span not at its offsets", f"{p['passage_id']}: {term!r}")
            for x in p.get("relations", []):
                for name in ("head", "tail"):
                    if text[x[f"{name}_start"] : x[f"{name}_end"]] != x[name]:
                        problems["relation span not at its offsets"] += 1

    rep.summary.update(planned=len(scope), annotated=len(annotated))
    missing = scope[~scope["article_id"].isin(annotated)]
    errors = {r["article_id"]: r.get("error", "") for r in iter_jsonl(folder.errors)}
    failed = {a: e for a, e in errors.items() if a not in annotated}
    if len(missing):
        per = missing.groupby(["group", "outlet"]).size().rename("not annotated").reset_index()
        rep.warning(
            "coverage",
            f"{len(missing)} of {len(scope)} planned articles are not annotated yet "
            f"({len(failed)} of them failed on the server; `annotate run` retries them)",
            per,
        )
    else:
        rep.info("coverage", f"all {len(scope)} planned articles are annotated")
    redone = sum(n > 1 for n in seen_records.values())
    if redone:
        rep.info("coverage", f"{redone} articles were annotated twice (a job stopped mid-article); the last counts")

    if c:
        windows = _rate_table(
            {g: Counter(failed=k["windows_failed"], windows=k["windows"]) for g, k in c.items()}, "failed", "windows"
        )
        passages = _rate_table(
            {g: Counter(failed=k["passages_failed"], passages=k["passages"]) for g, k in c.items()},
            "failed",
            "passages",
        )
        for label, t in (("passage selection", windows), ("target extraction", passages)):
            if not t.iloc[:, 2].sum():
                continue
            worst, gap = t["share"].max(), t["share"].max() - t["share"].min()
            msg = f"{label}: answers that were not valid JSON, per group (max {worst:.2%}, gap {gap:.2%})"
            if worst > v.max_failure or gap > v.max_failure_gap:
                rep.warning("answers", msg, t)
            else:
                rep.info("answers", msg, t)
        trunc = sum(k["windows_truncated"] + k["passages_truncated"] for k in c.values())
        if trunc:
            rep.warning("answers", f"{trunc} answers were cut at max_tokens = {settings.annotation.max_tokens}")
        none = _rate_table(
            {g: Counter(no_passage=k["no_passage"], articles=k["articles"]) for g, k in c.items()},
            "no_passage",
            "articles",
        )
        rep.info("passages", "articles in which the model selected no passage, per group", none)
        overview = pd.DataFrame(
            [
                {
                    "group": g,
                    "articles": k["articles"],
                    "passages": k["passages"] - k["controls"],
                    "controls": k["controls"],
                    "mentions": k["mentions"],
                    "mentions_per_passage": k["mentions"] / max(k["passages"], 1),
                }
                for g, k in sorted(c.items())
            ]
        )
        rep.info("overview", "what the model produced", overview)
        planned_controls = int(scope.loc[scope["article_id"].isin(annotated), "random_control"].sum())
        got = sum(k["controls"] for k in c.values())
        rep.info("controls", f"{got} random control passages in {planned_controls} articles planned to have them")

    for name, n in problems.items():
        rep.error("structure", f"{n} x {name}" + (f" (e.g. {examples[name]})" if name in examples else ""))
    if not problems and c:
        rep.info("structure", "categories, polarities, spans and passage ids are all valid")

    ids = sorted(annotated)
    if v.audit_articles and len(ids) > v.audit_articles:
        ids = sorted(random.Random(settings.seed).sample(ids, v.audit_articles))
    texts = load_texts(S.articles_path(settings), set(ids))
    bad, checked = [], 0
    want = set(ids)
    for r in folder.records():
        if r["article_id"] not in want or r["article_id"] not in texts:
            continue
        sentences = split_sentences(texts[r["article_id"]]["text"])
        for p in r["passages"]:
            checked += 1
            rebuilt = " ".join(s.text for s in sentences[p["sentence_start"] : p["sentence_end"] + 1])
            if rebuilt != p["text"]:
                bad.append(p["passage_id"])
    if bad:
        rep.error("text audit", f"{len(bad)} of {checked} passages do not reproduce their article (e.g. {bad[:3]})")
    elif checked:
        rep.info("text audit", f"all {checked} passages of {len(ids)} articles reproduce their article's sentences")

    mentions = Path(settings.path("data")) / S.MENTIONS.filename(settings.annotation.source)
    newest = max((f.stat().st_mtime for f in folder.part_files()), default=0)
    if folder.part_files() and (not mentions.exists() or mentions.stat().st_mtime < newest):
        rep.warning("tables", f"{mentions.name} is older than the outputs: run `rona-outlets annotate tables`")
    rep.write(folder.root)
    return rep
