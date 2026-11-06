"""How the outlet-level tests behave here."""

from __future__ import annotations

import pandas as pd
from outletwise.calibration import group_mde, rejection_rates, tests

from rona_outlets.analyses import units as U
from rona_outlets.analyses.base import Context

NAME = "calibration"
PRIMARY = "studentized_mean"
SENSITIVITY_TESTS = ("studentized_mean", "permutation_pooled")
SENSITIVITY = (
    ("variance", "all", "variance", 1.0),
    ("at_a", "a", "concentration", 1.0),
    ("at_b", "b", "concentration", 1.0),
    ("dispersed", "all", "concentration", 2.0),
)


def run(ctx: Context) -> dict:
    primary, c_s = ctx.settings.models.primary, ctx.settings.calibration
    spec = ctx.settings.spec(c_s.specification)
    tax = ctx.taxonomy
    units = U.reporting_units(tax, spec)
    m = U.spec_mentions(ctx.data.mentions(primary), tax, spec)
    passages = ctx.data.optional_passages()
    if spec.fallback_to_suggested and passages is None:
        return {"skipped": "passages.csv needed for the specification's fallback_to_suggested"}
    art = U.spec_articles(m, units, passages, spec, tax)
    which = tests(c_s.permutations, c_s.wild_reps)
    rows = []
    for i, unit in enumerate(units):
        for measure, frame, min_n in (
            ("article share", U.article_counts(art, unit), spec.min_outlet_articles),
            ("negative share", U.negative_counts(m, unit), spec.min_outlet_mentions),
        ):
            c = U.counts(frame, min_n)
            if not c.testable():
                continue
            seed = ctx.seed + 1000 * i
            p_obs = which[PRIMARY](c, seed)
            row = {
                "unit": unit,
                "name": tax.name(unit),
                "measure": measure,
                f"p_{PRIMARY}": p_obs,
                **rejection_rates(
                    c,
                    which,
                    c_s.sims,
                    c_s.alpha,
                    seed,
                    c_s.null_mean,
                    c_s.hold,
                    observed={PRIMARY: p_obs},
                    tail_alphas=tuple(c_s.tail_alphas),
                ),
            }
            if c_s.sensitivity:
                sub = {k: which[k] for k in SENSITIVITY_TESTS}
                for label, null_mean, hold, scale_b in SENSITIVITY:
                    r = rejection_rates(c, sub, c_s.sims, c_s.alpha, seed, null_mean, hold, scale_b=scale_b)
                    row.update({f"size_{k}_{label}": r[f"size_{k}"] for k in sub})
            if c_s.mde:
                r = group_mde(
                    c,
                    which[PRIMARY],
                    c_s.alpha,
                    ctx.settings.power.power,
                    c_s.mde_reps,
                    c_s.mde_step,
                    c_s.mde_max,
                    ctx.seed + 1000 * i + 7,
                )
                row.update(mde_typical=r["mde"], power_at_mde_typical=r["power_at_mde"])
            rows.append(row)
    t = pd.DataFrame(rows)
    ctx.store.write(NAME, "tests", t)
    sizes = [f"size_{k}" for k in which if f"size_{k}" in t.columns]
    return {"measures": len(t), **{c: round(float(t[c].mean()), 3) for c in sizes}}
