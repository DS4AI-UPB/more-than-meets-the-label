"""``annotate status`` (progress, speed, time left) and ``annotate prompts`` (what the model is asked)."""

from __future__ import annotations

import json
from datetime import datetime

import pandas as pd

from rona_outlets.annotation.annotator import Instrument
from rona_outlets.annotation.runner import load_texts
from rona_outlets.annotation.scope import RunFolder
from rona_outlets.config import Settings
from rona_outlets.data import schema as S
from rona_outlets.utils.io import iter_jsonl, read_json


def status(settings: Settings) -> str:
    folder = RunFolder.of(settings)
    scope = folder.scope()
    done = folder.done_ids()
    scope["done"] = scope["article_id"].isin(done)
    errors = {r["article_id"] for r in iter_jsonl(folder.errors)} - done
    per = (
        scope.groupby(["group", "outlet"])
        .agg(planned=("article_id", "size"), done=("done", "sum"))
        .assign(share=lambda d: (d["done"] / d["planned"]).round(3))
        .reset_index()
    )
    lines = [f"source {settings.annotation.source} ({settings.annotation.model}): {folder.root}", ""]
    lines.append(per.to_string(index=False))
    total, n_done = len(scope), int(scope["done"].sum())
    lines += ["", f"{n_done} of {total} articles done ({n_done / max(total, 1):.1%}); {len(errors)} failed, to retry"]
    now = datetime.now()
    active, rates, last_rates = [], [], []
    for p in sorted(folder.progress.glob("shard-*.json")):
        info = read_json(p) or {}
        age = (now - datetime.fromisoformat(info["updated"])).total_seconds() / 60 if info.get("updated") else 1e9
        finished = (info.get("done_this_job") or 0) + (info.get("errors_this_job") or 0) >= (
            info.get("todo_this_job") or 0
        )
        if info.get("stopped"):
            state = f"stopped ({info['stopped']})"
        elif finished:
            state = "finished"
        else:
            state = "running" if age < 10 else "no update for 10 min (job ended?)"
        active.append(
            f"  shard {info.get('shard')}: {info.get('done_this_job')} done this job, "
            f"{info.get('articles_per_hour')} articles/h, {info.get('completion_tokens_per_second')} tokens/s, "
            f"updated {age:.0f} min ago, {state}"
        )
        if info.get("articles_per_hour") and (info.get("done_this_job") or 0) >= 20:
            last_rates.append(float(info["articles_per_hour"]))
            if state == "running":
                rates.append(float(info["articles_per_hour"]))
    if active:
        lines += ["", "shards:"] + active
    if rates:
        left = (total - n_done) / sum(rates)
        lines.append(f"\nat the current speed of the running shards ({sum(rates):.0f} articles/h): {left:.1f} h left")
    elif last_rates and n_done < total:
        per_job = sum(last_rates) / len(last_rates)
        hours = (total - n_done) / per_job
        lines.append(
            f"\nat the speed of the last jobs ({per_job:.0f} articles/h per job), the {total - n_done} articles left "
            f"need about {hours:.0f} job-hours: e.g. {hours / 4:.1f} h with 4 jobs at once"
        )
    return "\n".join(lines)


def show_prompts(settings: Settings, article_id: str | None = None) -> str:
    ins = Instrument.from_settings(settings)
    articles_csv = S.articles_path(settings)
    if article_id is None:
        folder = RunFolder.of(settings)
        if folder.scope_csv.exists():
            article_id = str(folder.scope()["article_id"].iloc[0])
        else:
            article_id = str(pd.read_csv(articles_csv, usecols=["article_id"], nrows=1, dtype=str).iloc[0, 0])
    texts = load_texts(articles_csv, {article_id})
    if article_id not in texts:
        raise KeyError(f"{article_id} is not in {articles_csv}")
    a = texts[article_id]
    prompts = ins.passage_prompts(a["text"], a["title"])
    out = [f"# {article_id}: {len(prompts)} window(s)", "", "## passage selection, window 1", "", prompts[0]]
    out += ["", "## JSON schema of passage selection", "", json.dumps(ins.passage_schema, indent=2)]
    example = " ".join(a["text"].split()[:120])
    out += [
        "",
        "## target extraction (on the first 120 words, as an example)",
        "",
        ins.aspect_prompt(example, ins.title(a["title"])),
    ]
    return "\n".join(out)
