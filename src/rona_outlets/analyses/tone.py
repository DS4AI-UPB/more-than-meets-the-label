"""RQ2, tone: the share of negative mentions in each unit, with the mention and with the outlet as the unit."""

from __future__ import annotations

import pandas as pd
from outletwise.effects import odds_ratio, two_proportion_p, wilson
from outletwise.multiple import holm

from rona_outlets.analyses import units as U
from rona_outlets.analyses.base import Context
from rona_outlets.analyses.estimands import add_holm, effective_outlets, outlet_tests
from rona_outlets.config import OutletTestSettings, Specification
from rona_outlets.data import schema as S
from rona_outlets.outlets import GROUPS, RELIABLE, UNRELIABLE

NAME = "tone"


def mention_level(m: pd.DataFrame, units: tuple[str, ...]) -> pd.DataFrame:
    """Polarity counts, negative share (95% Wilson interval) and net sentiment per unit and group."""
    rows = []
    for unit in units:
        for g in GROUPS:
            x = m[(m["unit"] == unit) & (m["group"] == g)]
            if not len(x):
                continue
            pc = x["polarity"].value_counts()
            neg = int(pc.get("negative", 0))
            lo, hi = wilson(neg, len(x))
            rows.append(
                {
                    "unit": unit,
                    "group": g,
                    "mentions": len(x),
                    **{p: int(pc.get(p, 0)) for p in S.POLARITIES},
                    "negative_share": neg / len(x),
                    "ci_low": lo,
                    "ci_high": hi,
                    "net_sentiment": (pc.get("positive", 0) - neg) / len(x),
                }
            )
    return pd.DataFrame(rows, columns=MENTION_COLUMNS)


MENTION_COLUMNS = ["unit", "group", "mentions", *S.POLARITIES, "negative_share", "ci_low", "ci_high", "net_sentiment"]


def outlet_level(
    m: pd.DataFrame,
    units: tuple[str, ...],
    spec: Specification,
    s: OutletTestSettings,
    seed: int,
    mention_table: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for unit in units:
        c = U.counts(U.negative_counts(m, unit), spec.min_outlet_mentions)
        row = {"unit": unit, **outlet_tests(c, s, seed)}
        row["effective_outlets_a"] = effective_outlets(c.n[~c.is_b])
        row["effective_outlets_b"] = effective_outlets(c.n[c.is_b])
        mt = mention_table[mention_table["unit"] == unit].set_index("group")
        if set(GROUPS) <= set(mt.index):
            a, b = mt.loc[RELIABLE], mt.loc[UNRELIABLE]
            row.update(
                mention_share_a=a["negative_share"],
                mention_share_b=b["negative_share"],
                mention_odds_ratio=odds_ratio(b["negative_share"], a["negative_share"]),
                mention_p=two_proportion_p(a["negative"], a["mentions"], b["negative"], b["mentions"]),
            )
        rows.append(row)
    return add_holm(pd.DataFrame(rows), holm)


def analyse(mentions: pd.DataFrame, ctx: Context, spec: Specification) -> dict:
    tax = ctx.taxonomy
    units = U.reporting_units(tax, spec)
    m = U.spec_mentions(mentions, tax, spec)
    mt = mention_level(m, units)
    tests = outlet_level(m, units, spec, ctx.settings.outlet_tests, ctx.seed, mt)
    tests.insert(1, "name", tests["unit"].map(tax.name))
    counts = pd.concat([U.negative_counts(m, u).assign(unit=u) for u in units], ignore_index=True)
    return {"mentions": mt, "tests": tests, "outlet_counts": counts.rename(columns={"k": "negative", "n": "mentions"})}


def run(ctx: Context) -> dict:
    primary = ctx.settings.models.primary
    mentions = ctx.data.mentions(primary)
    summary = {}
    for name in ctx.settings.tone.specifications:
        r = analyse(mentions, ctx, ctx.settings.spec(name))
        ctx.store.write(NAME, f"{name}_mentions", r["mentions"])
        ctx.store.write(NAME, f"{name}_tests", r["tests"])
        ctx.store.write(NAME, f"{name}_outlet_counts", r["outlet_counts"])
        t = r["tests"]
        summary[name] = t.loc[t.get("p_mean_student_holm", t["p_holm"]) < 0.05, "unit"].tolist()
    return {"holm_significant_typical_outlet": summary}
