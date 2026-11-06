"""Command line: ``rona-outlets <command>`` (or ``python -m rona_outlets <command>``).

From the raw files to the input tables:
clean               the scraper's files in data/raw -> data/articles.csv (reports in data/cleaning/)
verify              checks of the raw files, the corpus and the model outputs (exit code 1 on errors)
annotate plan       which articles the model reads -> data/annotations/<source>/
annotate run        one shard of the annotation, against a vLLM server
annotate status     progress per group and outlet, speed, time left
annotate tables     the model outputs -> passages.csv, mentions_<source>.csv, relations_<source>.csv
annotate refine     ALTELE mentions -> the model's proposed categories (config/other_split.json)
annotate prompts    the prompts of one article, without calling the model
embed [what]        sentence embeddings of the articles and of the targets
themes [system]     fit the theme models: bertopic, lda, nmf, targets -> data/themes/
finetune            fine-tune transformer classifiers on the probe's folds (GPU) -> data/transformer/

The analyses:
run                 run the analyses (all, or --only / --skip some); results/<analysis>/*.csv
tables              LaTeX rows of the manuscript's tables          -> results/tables/tab_*.tex
figures             the manuscript's figures (PDF and PNG)         -> results/figures/
report              key numbers of every research question       -> results/report.md
all                 run, tables, figures and report
check-data          which input tables exist, and whether they follow the data contract
validation-sample   draw the hand-validation sample: a blind sheet and a private key in data/
numcheck TEX...     numbers of the manuscript that occur in no result file
demo FOLDER         a synthetic project with planted effects, run end to end (--from-raw: from raw files)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from rona_outlets import __version__

log = logging.getLogger("rona_outlets")


def _settings(args):
    from rona_outlets.config import load_settings

    s = load_settings(args.config)
    return s.with_paths(data=getattr(args, "data", None), results=getattr(args, "results", None))


def _context(args):
    from rona_outlets.analyses.base import Context

    return Context.from_settings(_settings(args))


def cmd_run(args) -> int:
    from rona_outlets import pipeline

    res = pipeline.run(_settings(args), args.only, args.skip, resume=args.resume)
    return 1 if any(r["status"] == "error" for r in res.values()) else 0


def cmd_tables(args) -> int:
    from rona_outlets.reporting.tables import Tables

    ctx = _context(args)
    folder = Path(args.out) if args.out else Path(ctx.store.root) / "tables"
    for p in Tables(ctx.store, ctx.settings, ctx.taxonomy).write(folder):
        log.info("wrote %s", p)
    return 0


def cmd_figures(args) -> int:
    from rona_outlets.reporting.figures import Figures

    ctx = _context(args)
    folder = Path(args.out) if args.out else Path(ctx.store.root) / "figures"
    supp = Path(args.out_supp) if getattr(args, "out_supp", None) else folder
    for name, r in Figures(ctx.store, ctx.settings, ctx.taxonomy, folder, supp).all().items():
        log.info("%-18s %s", name, r if isinstance(r, str) else ", ".join(p.name for p in r))
    return 0


def cmd_report(args) -> int:
    from rona_outlets.reporting.summary import write

    ctx = _context(args)
    log.info("wrote %s", write(ctx.store, ctx.settings, ctx.taxonomy))
    return 0


def cmd_all(args) -> int:
    code = cmd_run(args)
    for step in (cmd_tables, cmd_figures, cmd_report):
        args.out = None
        step(args)
    return code


def cmd_check(args) -> int:
    from rona_outlets.data import schema as S
    from rona_outlets.data.loaders import DataError

    ctx = _context(args)
    inv = ctx.data.inventory()
    print(inv[["file", "present", "rows"]].to_string(index=False))
    if not inv["present"].any():
        print(f"\nNo input tables in {ctx.data.data_dir}: try `rona-outlets demo <folder>`.")
        return 1
    problems = 0
    loaders = {
        "articles.csv": ctx.data.articles,
        "passages.csv": ctx.data.passages,
        "splits.csv": ctx.data.splits,
    }
    loaders.update({S.MENTIONS.filename(s): (lambda s=s: ctx.data.mentions(s)) for s in ctx.data.sources})
    loaders.update({S.RELATIONS.filename(s): (lambda s=s: ctx.data.relations(s)) for s in ctx.data.sources})
    loaders.update({S.ANNOTATED.filename(s): (lambda s=s: ctx.data.annotated(s)) for s in ctx.data.sources})
    for name, load in loaders.items():
        if not (Path(ctx.data.data_dir) / name).exists():
            continue
        try:
            load()
            print(f"ok      {name}")
        except (DataError, ValueError, KeyError) as exc:
            problems += 1
            print(f"PROBLEM {name}: {exc}")
    return 1 if problems else 0


def cmd_validation_sample(args) -> int:
    import pandas as pd

    from rona_outlets.analyses import validation as V
    from rona_outlets.data import schema as S

    ctx = _context(args)
    m = ctx.data.mentions(ctx.settings.models.primary)
    passages = ctx.data.passages(with_text=True) if ctx.data.has(S.PASSAGES) else None
    sheet, key = V.draw_sample(m, passages, ctx, args.spec, args.n)
    d = Path(ctx.data.data_dir)
    sheet.to_csv(d / V.SHEET_FILE, index=False)
    second = V.sheet_b(sheet, key)
    second.to_csv(d / V.SHEET_B_FILE, index=False)
    key.to_csv(d / V.KEY_FILE, index=False)
    r_sheet, r_key = pd.DataFrame(), pd.DataFrame()
    if ctx.settings.validation.recall_per_outlet > 0 and ctx.data.has(S.PASSAGES):
        r_sheet, r_key = V.draw_recall_sample(
            ctx.data.passages(include_controls=True, with_text=True),
            ctx.data.mentions(ctx.settings.models.primary, include_controls=True),
            ctx.settings.validation.recall_per_outlet,
            ctx.seed,
        )
        if len(r_sheet):
            r_sheet.to_csv(d / V.RECALL_SHEET_FILE, index=False)
            r_key.to_csv(d / V.RECALL_KEY_FILE, index=False)
            print(
                f"Recall frame: {len(r_sheet)} random passages in {d / V.RECALL_SHEET_FILE}; coders list the targets "
                f"of each passage in {d / V.RECALL_LABELS_FILE} (item_id, coder, target, category_human, "
                "polarity_human; one row per target)."
            )
    print(
        f"{len(sheet)} items for coder A ({d / V.SHEET_FILE}) and {len(second)} of them for coder B "
        f"({d / V.SHEET_B_FILE}); the private key is {d / V.KEY_FILE}. Collect the labels in {d / V.LABELS_FILE} "
        "(columns item_id, coder = A / B / adjudicated, category_human, polarity_human), then run "
        "`rona-outlets run --only validation`."
    )
    return 0


def cmd_numcheck(args) -> int:
    from rona_outlets.reporting.numcheck import check

    ctx = _context(args)
    t = check([Path(f) for f in args.tex], Path(ctx.store.root))
    for f, g in t.groupby("file", sort=False):
        print(f"===== {f}: {len(g)} numbers not found in the results")
        for _, r in g.iterrows():
            print(f"  {r['number']:>10} | {r['context']}")
    if not len(t):
        print("every number was found in the results")
    return 0


def cmd_clean(args) -> int:
    from rona_outlets.corpus.cleaning import clean
    from rona_outlets.data import schema as S
    from rona_outlets.outlets import OutletRegistry

    s = _settings(args)
    registry = OutletRegistry.of(s)
    clean(
        s.path("raw"),
        S.articles_path(s),
        s.path("cleaning"),
        s.cleaning,
        set(registry.groups()),
    )
    log.info("corpus: %s; reports: %s", S.articles_path(s), s.path("cleaning"))
    return 0


def cmd_verify(args) -> int:
    from rona_outlets.annotation import audit
    from rona_outlets.annotation.scope import RunFolder
    from rona_outlets.corpus import verify

    s = _settings(args)
    status = []
    if args.what in ("all", "corpus"):
        rep = verify.run(s)
        rep.echo()
        log.info("report: %s", s.path("cleaning") / "verification.md")
        status.append(rep.status)
    folder = RunFolder.of(s)
    if args.what == "annotations" or (args.what == "all" and folder.run_json.exists()):
        rep = audit.run(s)
        rep.echo()
        log.info("report: %s", folder.root / "verification.md")
        status.append(rep.status)
    return 1 if "errors" in status else 0


def _refine(s, out: str | None) -> bool:
    """annotate refine: ALTELE split by the model's proposed categories; prints and saves the shares and rules."""
    from rona_outlets.annotation.refine import run as refine

    r = refine(s, data_dir=out)
    if not r:
        return False
    folder = Path(out or s.path("data"))
    for name, t in r.items():
        t.to_csv(folder / f"refine_{s.annotation.source}_{name}.csv")
    fmt = {"float_format": lambda x: f"{x:.4f}"}
    print("refined categories, share of all mentions per group:")
    print(r["category_shares"].to_string(**fmt))
    print()
    print("ALTELE mentions by rule (counts):")
    print(r["rules"].to_string())
    print()
    print("ALTELE mentions by rule (share per group):")
    print(r["rule_shares"].to_string(**fmt))
    return True


def cmd_annotate(args) -> int:
    from rona_outlets.annotation import scope as SC

    s = _settings(args)
    if args.step == "plan":
        sc = SC.plan(s, force=args.force)
        print(SC.describe_scope(sc).to_string(index=False))
        return 0
    if args.step == "run":
        from rona_outlets.annotation.client import make_client
        from rona_outlets.annotation.runner import parse_shard, run_shard

        shard, shards = parse_shard(args.shard)
        res = run_shard(
            s,
            make_client(s.annotation, args.base_url),
            shard,
            shards,
            limit=args.limit,
            max_minutes=args.max_minutes,
            check_server=not args.no_check,
        )
        return 0 if res.errors == 0 or res.done > 0 else 1
    if args.step == "status":
        from rona_outlets.annotation.status import status

        print(status(s))
        return 0
    if args.step == "tables":
        from rona_outlets.annotation.tables import build

        build(s, args.out)
        _refine(s, args.out)
        return 0
    if args.step == "refine":
        return 0 if _refine(s, args.out) else 1
    if args.step == "prompts":
        from rona_outlets.annotation.status import show_prompts

        print(show_prompts(s, args.article_id))
        return 0
    raise ValueError(args.step)


def cmd_embed(args) -> int:
    from rona_outlets.data.loaders import InputData
    from rona_outlets.embeddings.build import embed_articles, embed_targets
    from rona_outlets.outlets import OutletRegistry

    s = _settings(args)
    if args.what in ("all", "articles"):
        embed_articles(s)
    if args.what in ("all", "targets"):
        data = InputData(s.path("data"), OutletRegistry.of(s))
        targets = data.mentions(s.models.primary)[["target"]].copy()
        del data
        embed_targets(s, targets)
    return 0


def cmd_themes(args) -> int:
    from rona_outlets.themes.fit import fit_all

    s = _settings(args)
    for system, q in fit_all(s, args.systems or None).items():
        log.info("%-9s %s", system, q)
    return 0


def cmd_finetune(args) -> int:
    from rona_outlets.finetune import EVALUATIONS, run

    s = _settings(args)
    run(s, args.models or None, tuple(args.evaluations or EVALUATIONS), args.device)
    return 0


def cmd_demo(args) -> int:
    if args.from_raw:
        from rona_outlets.synthetic_raw import write_raw_project

        cfg = write_raw_project(args.folder, fast=not args.full)
        log.info("synthetic raw project: %s", cfg)
        args.config, args.data, args.results = str(cfg), None, None
        steps = [
            (cmd_clean, {}),
            (cmd_verify, {"what": "corpus"}),
            (cmd_annotate, {"step": "plan", "force": True}),
        ]
        steps += [
            (
                cmd_annotate,
                {
                    "step": "run",
                    "shard": f"{i}/2",
                    "base_url": None,
                    "limit": 0,
                    "max_minutes": None,
                    "no_check": False,
                },
            )
            for i in range(2)
        ]
        steps += [
            (cmd_annotate, {"step": "tables", "out": None}),
            (cmd_verify, {"what": "annotations"}),
            (cmd_embed, {"what": "all"}),
            (cmd_themes, {"systems": None}),
        ]
        for fn, extra in steps:
            for k, v in extra.items():
                setattr(args, k, v)
            if fn(args):
                log.error("demo stopped at %s", fn.__name__)
                return 1
    else:
        from rona_outlets.synthetic import write_project

        cfg = write_project(args.folder, fast=not args.full)
        log.info("synthetic project: %s", cfg)
        args.config, args.data, args.results = str(cfg), None, None
    args.only, args.skip, args.resume = None, None, False
    return cmd_all(args)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="rona-outlets", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--version", action="version", version=f"rona-outlets {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    def common(p, data=True):
        p.add_argument("--config", default=None, help="settings file (default: config/default.toml)")
        if data:
            p.add_argument("--data", default=None, help="input tables folder (overrides [paths] data)")
            p.add_argument("--results", default=None, help="results folder (overrides [paths] results)")
        p.add_argument("-v", "--verbose", action="store_true")
        return p

    from rona_outlets.pipeline import BY_NAME

    for name, fn, helptext in (("run", cmd_run, "run the analyses"), ("all", cmd_all, "run, tables, figures, report")):
        p = common(sub.add_parser(name, help=helptext))
        p.add_argument("--only", nargs="+", choices=list(BY_NAME))
        p.add_argument("--skip", nargs="+", choices=list(BY_NAME))
        p.add_argument("--resume", action="store_true", help="skip analyses whose inputs and settings are unchanged")
        p.set_defaults(func=fn, out=None)
    for name, fn, helptext in (("tables", cmd_tables, "LaTeX table rows"), ("figures", cmd_figures, "figures")):
        p = common(sub.add_parser(name, help=helptext))
        p.add_argument("--out", default=None)
        if name == "figures":
            p.add_argument("--out-supp", default=None, help="supplementary figures (default: --out)")
        p.set_defaults(func=fn)
    common(sub.add_parser("report", help="results/report.md")).set_defaults(func=cmd_report)
    common(sub.add_parser("clean", help="raw scraper files -> data/articles.csv")).set_defaults(func=cmd_clean)
    p = common(sub.add_parser("verify", help="check the raw files, the corpus and the model outputs"))
    p.add_argument("what", nargs="?", default="all", choices=["all", "corpus", "annotations"])
    p.set_defaults(func=cmd_verify)
    p = sub.add_parser("annotate", help="the measuring model: plan, run, status, tables, prompts")
    steps = p.add_subparsers(dest="step", required=True)
    q = common(steps.add_parser("plan", help="which articles the model reads"))
    q.add_argument("--force", action="store_true", help="replace an existing plan (same instrument and corpus)")
    q = common(steps.add_parser("run", help="one shard, against an OpenAI-compatible server"))
    q.add_argument("--shard", default="0/1", help="I/N: this job's share of the articles (default 0/1: all)")
    q.add_argument("--base-url", default=None, help="the server (default: [annotation] base_url)")
    q.add_argument("--limit", type=int, default=0, help="at most this many articles (a pilot)")
    q.add_argument("--max-minutes", type=float, default=None, help="stop taking new articles after this time")
    q.add_argument("--no-check", action="store_true", help="skip the server probe")
    common(steps.add_parser("status", help="progress and time left"))
    q = common(steps.add_parser("tables", help="outputs -> the tidy tables"))
    q.add_argument("--out", default=None, help="default: [paths] data")
    q = common(steps.add_parser("refine", help="ALTELE mentions -> the model's proposed categories"))
    q.add_argument("--out", default=None, help="the folder of mentions_<source>.csv (default: [paths] data)")
    q = common(steps.add_parser("prompts", help="the prompts of one article, without calling the model"))
    q.add_argument("--article-id", default=None, help="default: the first planned article")
    for q in steps.choices.values():
        q.set_defaults(func=cmd_annotate)
    common(sub.add_parser("check-data", help="check the input tables")).set_defaults(func=cmd_check)
    p = common(sub.add_parser("embed", help="sentence embeddings of the articles and targets"))
    p.add_argument("what", nargs="?", default="all", choices=["all", "articles", "targets"])
    p.set_defaults(func=cmd_embed)
    p = common(sub.add_parser("themes", help="fit the theme models (bertopic, lda, nmf, targets)"))
    p.add_argument("systems", nargs="*", choices=["bertopic", "lda", "nmf", "targets"])
    p.set_defaults(func=cmd_themes)
    p = common(sub.add_parser("finetune", help="fine-tune transformer classifiers (GPU)"))
    p.add_argument("--models", nargs="*", help="Hugging Face ids (default: [transformer] models)")
    p.add_argument("--evaluations", nargs="*", choices=["random", "outlets_held_out"])
    p.add_argument("--device", default=None, help="cuda / cpu (default: cuda when available)")
    p.set_defaults(func=cmd_finetune)
    p = common(sub.add_parser("validation-sample", help="draw the hand-validation sample"))
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--spec", default="main")
    p.set_defaults(func=cmd_validation_sample)
    p = common(sub.add_parser("numcheck", help="manuscript numbers missing from the results"))
    p.add_argument("tex", nargs="+")
    p.set_defaults(func=cmd_numcheck)
    p = sub.add_parser("demo", help="synthetic project, run end to end")
    p.add_argument("folder")
    p.add_argument("--full", action="store_true", help="the paper's numbers of permutations (slow)")
    p.add_argument("--from-raw", action="store_true", help="start from raw scraper files (rule-based model)")
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_demo)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )
    for noisy in ("matplotlib", "PIL", "fontTools"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
