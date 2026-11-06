"""The general simulation study of the outlet-level tests."""

from __future__ import annotations

import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import pandas as pd
from outletwise import simstudy as SS

from rona_outlets.analyses.base import Context

NAME = "simstudy"
log = logging.getLogger("rona_outlets")


def cells(s) -> list[SS.Cell]:
    out = []
    for (m_a, m_b), ratio, vsd, rho, dist in product(s.designs, s.ratios, s.volume_sd, s.rho, s.distributions):
        if vsd == 0 and rho != 0:
            continue
        out.append(
            SS.Cell(int(m_a), int(m_b), float(ratio), float(vsd), float(rho), dist, s.mean, s.tau, s.median_n, s.min_n)
        )
    return out


def tasks(s) -> list[tuple]:
    glmm_designs = {(int(a), int(b)) for a, b in s.glmm_designs}
    out = []
    for i, cell in enumerate(cells(s)):
        scen = ["typical_null", "alternative"] + (["pooled_null"] if cell.estimands_part else [])
        for sc in scen:
            glmm = sc == "typical_null" and (cell.m_a, cell.m_b) in glmm_designs
            out.append((f"{i}:{sc}", cell, sc, False))
            if glmm:
                out.append((f"{i}:{sc}:glmm", cell, sc, True))
    return out


def _run_task(task: tuple, s_dict: dict, seed: int) -> dict:
    key, cell, scenario, glmm = task
    if glmm:
        which = {"glmm": SS.tests(s_dict["permutations"], s_dict["wild_reps"], glmm=True)["glmm"]}
        sims = s_dict["glmm_sims"]
    else:
        which = SS.tests(s_dict["permutations"], s_dict["wild_reps"])
        sims = s_dict["power_sims"] if scenario == "alternative" else s_dict["sims"]
    task_seed = seed + 7919 * int(key.split(":")[0]) + {"typical_null": 1, "pooled_null": 2, "alternative": 3}[scenario]
    row = SS.run_scenario(
        cell,
        scenario,
        sims,
        task_seed + (500 if glmm else 0),
        which,
        s_dict["alpha"],
        s_dict["effect"],
        0 if glmm else s_dict["interval_sims"],
        s_dict["permutations"],
    )
    return {"key": key, **row}


def _run_calibrated(cell: SS.Cell, s_dict: dict, seed: int) -> dict:
    return SS.run_calibrated(
        cell, s_dict["calibrated_outer"], s_dict["calibrated_inner"], seed, s_dict["permutations"], s_dict["alpha"]
    )


def _workers(n: int) -> int:
    return n if n > 0 else max(1, (os.cpu_count() or 2) - 1)


def run(ctx: Context) -> dict:
    s = ctx.settings.simstudy
    keys = (
        "permutations",
        "wild_reps",
        "sims",
        "power_sims",
        "glmm_sims",
        "alpha",
        "effect",
        "interval_sims",
        "calibrated_outer",
        "calibrated_inner",
    )
    s_dict = {k: getattr(s, k) for k in keys}
    root = Path(ctx.store.root) / NAME
    root.mkdir(parents=True, exist_ok=True)
    partial = root / "grid_partial.csv"
    done = pd.read_csv(partial) if partial.exists() else pd.DataFrame(columns=["key"])
    todo = [t for t in tasks(s) if t[0] not in set(done["key"])]
    log.info("simstudy: %d tasks to run, %d done, %d workers", len(todo), len(done), _workers(s.workers))
    rows = done.to_dict("records")
    with ProcessPoolExecutor(_workers(s.workers)) as pool:
        futures = {pool.submit(_run_task, t, s_dict, ctx.seed): t for t in todo}
        for f in as_completed(futures):
            rows.append(f.result())
            pd.DataFrame(rows).to_csv(partial, index=False)
            log.info("simstudy: %s done (%d of %d)", futures[f][0], len(rows), len(rows) + len(todo) - len(rows))
    grid = _merge(pd.DataFrame(rows))
    ctx.store.write(NAME, "grid", grid)
    cal_rows = []
    if s.calibrated_outer > 0:
        designs = [list(d) for d in s.calibrated_designs]
        cal_cells = [
            c
            for c in cells(s)
            if [c.m_a, c.m_b] in designs
            and c.ratio in s.calibrated_ratios
            and c.volume_sd == s.calibrated_volume_sd
            and c.rho == 0
        ]
        with ProcessPoolExecutor(_workers(s.workers)) as pool:
            futures = [pool.submit(_run_calibrated, c, s_dict, ctx.seed + 31 * i) for i, c in enumerate(cal_cells)]
            cal_rows = [f.result() for f in futures]
        ctx.store.write(NAME, "calibrated", pd.DataFrame(cal_rows))
    tail_rows, boot_rows = [], []
    if s.tail_sims > 0:
        designs = [list(d) for d in s.tail_designs]
        tail_cells = [c for c in cells(s) if [c.m_a, c.m_b] in designs]
        with ProcessPoolExecutor(_workers(s.workers)) as pool:
            futures = [
                pool.submit(SS.run_tails, c, s.tail_sims, ctx.seed + 53 * i, s.tail_permutations, tuple(s.tail_alphas))
                for i, c in enumerate(tail_cells)
            ]
            tail_rows = [f.result() for f in futures]
        ctx.store.write(NAME, "tails", pd.DataFrame(tail_rows))
    if s.bootstrap_outer > 0:
        designs = [list(d) for d in s.calibrated_designs]
        boot_cells = [
            c
            for c in cells(s)
            if [c.m_a, c.m_b] in designs
            and c.ratio in s.calibrated_ratios
            and c.volume_sd == s.calibrated_volume_sd
            and c.rho == 0
        ]
        with ProcessPoolExecutor(_workers(s.workers)) as pool:
            futures = [
                pool.submit(SS.run_bootstrap_lrt, c, s.bootstrap_outer, s.bootstrap_reps, ctx.seed + 71 * i)
                for i, c in enumerate(boot_cells)
            ]
            boot_rows = [f.result() for f in futures]
        ctx.store.write(NAME, "bootstrap_lrt", pd.DataFrame(boot_rows))
    cells_run = int(grid["key"].nunique()) if len(grid) else 0
    return {
        "cells": cells_run,
        "rows": len(grid),
        "calibrated_cells": len(cal_rows),
        "tail_cells": len(tail_rows),
        "bootstrap_cells": len(boot_rows),
    }


def _merge(t: pd.DataFrame) -> pd.DataFrame:
    if t.empty:
        return t
    t = t.copy()
    t["task"] = t["key"].astype(str).str.replace(":glmm", "", regex=False)
    is_glmm = t["key"].astype(str).str.endswith(":glmm")
    g = t[is_glmm][["task", "reject_glmm", "sims"]].rename(columns={"sims": "sims_glmm"})
    main = t[~is_glmm].drop(columns=["reject_glmm"], errors="ignore")
    out = main.merge(g, on="task", how="left").drop(columns=["key"]).rename(columns={"task": "key"})
    order = ["m_a", "m_b", "ratio", "volume_sd", "rho", "dist", "scenario"]
    return out.sort_values(order).reset_index(drop=True)
