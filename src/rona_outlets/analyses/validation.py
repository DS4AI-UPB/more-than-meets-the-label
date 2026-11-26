"""Hand validation of the model's labels: draw the sample, then score it and correct the outlet-level measures."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from outletwise.effects import wilson
from outletwise.outlet_level import OutletCounts, studentized_permutation_test

from rona_outlets.analyses import units as U
from rona_outlets.analyses.base import Context
from rona_outlets.data import schema as S
from rona_outlets.outlets import GROUPS, RELIABLE, UNRELIABLE
from rona_outlets.stats import agreement as A

NAME = "validation"
LABELS_FILE = "validation_labels.csv"
KEY_FILE = "validation_key_private.csv"
SHEET_FILE = "validation_sheet_blind_A.csv"
SHEET_B_FILE = "validation_sheet_blind_B.csv"
RECALL_SHEET_FILE = "validation_recall_sheet.csv"
RECALL_KEY_FILE = "validation_recall_key_private.csv"
RECALL_LABELS_FILE = "validation_recall_labels.csv"
POLARITIES = ("negative", "neutral", "positive")


def allocate(sizes: pd.Series, n: int, minimum: int) -> pd.Series:
    minimum = min(minimum, max(n // max(len(sizes), 1), 0))
    base = np.minimum(sizes, minimum)
    rest = max(n - base.sum(), 0)
    extra = (sizes - base) / max((sizes - base).sum(), 1) * rest
    alloc = base + np.floor(extra).astype(int)
    short = n - alloc.sum()
    order = (extra - np.floor(extra)).sort_values(ascending=False).index
    for idx in order[: max(short, 0)]:
        if alloc[idx] < sizes[idx]:
            alloc[idx] += 1
    return np.minimum(alloc, sizes).astype(int)


def allocate_even(sizes: pd.Series, n: int) -> pd.Series:
    alloc = pd.Series(0, index=sizes.index, dtype=int)
    left = int(min(n, sizes.sum()))
    while left > 0:
        open_ = alloc[alloc < sizes].index
        share = max(left // len(open_), 1)
        for idx in open_:
            take = int(min(share, sizes[idx] - alloc[idx], left))
            alloc[idx] += take
            left -= take
            if left == 0:
                break
    return alloc


def _strata(m: pd.DataFrame, design: str, v, n: int | None) -> tuple[list[str], pd.Series, pd.Series]:
    if design == "group_unit":
        keys = ["group", "unit"]
        sizes = m.groupby(keys).size()
        return keys, sizes, allocate(sizes, n or v.sample_size, v.min_per_stratum)
    keys = ["outlet", "polarity"]
    sizes = m.groupby(keys).size()
    per = n or v.per_outlet
    alloc = pd.concat([allocate_even(g.droplevel(0), per).rename(o) for o, g in sizes.groupby(level=0)])
    alloc.index = sizes.index
    return keys, sizes, alloc


def draw_sample(
    mentions: pd.DataFrame, passages: pd.DataFrame | None, ctx: Context, spec_name: str = "main", n: int | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(blind sheet of coder A, private key)."""
    v = ctx.settings.validation
    spec = ctx.settings.spec(spec_name)
    m = U.with_units(mentions, ctx.taxonomy, spec).reset_index(drop=True)
    m = m[m["unit"].isin(U.reporting_units(ctx.taxonomy, spec)) & m["polarity"].isin(POLARITIES)]
    keys, sizes, alloc = _strata(m, v.design, v, n)
    rng = np.random.default_rng(ctx.seed)
    picks = []
    for key, k in alloc.items():
        key = key if isinstance(key, tuple) else (key,)
        sel = np.ones(len(m), bool)
        for col, val in zip(keys, key):
            sel &= (m[col] == val).to_numpy()
        picks += list(rng.choice(m.index[sel].to_numpy(), size=int(k), replace=False))
    sample = m.loc[sorted(picks)].sample(frac=1, random_state=ctx.seed).reset_index(drop=True)
    sample.insert(0, "item_id", [f"v{i:04d}" for i in range(1, len(sample) + 1)])
    text = dict(zip(passages["passage_id"], passages["text"])) if passages is not None and "text" in passages else {}
    sheet = pd.DataFrame(
        {
            "item_id": sample["item_id"],
            "passage": sample["passage_id"].map(text).fillna(""),
            "target": sample["target"],
            "category_human": "",
            "polarity_human": "",
            "comment": "",
        }
    )
    original = sample["category_model"] if "category_model" in sample.columns else sample["category"]
    key = sample[["item_id", "passage_id", "article_id", "outlet", "group", "unit", "category", "polarity"]].rename(
        columns={"category": "category_model", "polarity": "polarity_model"}
    )
    key["category_original"] = original.to_numpy()
    weights = (sizes / alloc.replace(0, np.nan)).rename("weight").reset_index()
    key = key.merge(
        weights.rename(columns={"polarity": "polarity_model"}) if "polarity" in keys else weights,
        on=[k if k != "polarity" else "polarity_model" for k in keys],
        how="left",
    )
    key["double"] = rng.random(len(key)) < v.double_coded
    return sheet, key


def sheet_b(sheet: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    ids = set(key.loc[key["double"].astype(str).str.lower().isin(["true", "1"]), "item_id"])
    return sheet[sheet["item_id"].isin(ids)].sample(frac=1, random_state=7).reset_index(drop=True)


def draw_recall_sample(
    passages: pd.DataFrame,
    mentions: pd.DataFrame,
    per_outlet: int,
    seed: int,
    registry_groups: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(blind sheet, private key) of the recall frame: up to `per_outlet` random control passages per outlet."""
    ctl = passages[passages.get("selection", pd.Series("", index=passages.index)) == S.RANDOM]
    rng = np.random.default_rng(seed + 1)
    picks = []
    for _, g in ctl.groupby("outlet", sort=True):
        k = min(per_outlet, len(g))
        picks.append(g.loc[rng.choice(g.index.to_numpy(), size=k, replace=False)])
    if not picks:
        return pd.DataFrame(), pd.DataFrame()
    sample = pd.concat(picks).sample(frac=1, random_state=seed).reset_index(drop=True)
    sample.insert(0, "item_id", [f"r{i:04d}" for i in range(1, len(sample) + 1)])
    sheet = sample[["item_id"]].assign(passage=sample.get("text", pd.Series("", index=sample.index)).fillna(""))
    model = mentions[mentions["passage_id"].isin(set(sample["passage_id"]))]
    found = (
        model.assign(
            t=model["target"].astype(str)
            + " | "
            + model["category"].astype(str)
            + " | "
            + model["polarity"].astype(str)
        )
        .groupby("passage_id")["t"]
        .apply(lambda x: " || ".join(x))
    )
    key = sample[["item_id", "passage_id", "article_id", "outlet"]].copy()
    groups = registry_groups or {}
    key["group"] = sample["group"] if "group" in sample.columns else key["outlet"].map(groups)
    key["model_targets"] = key["passage_id"].map(found).fillna("")
    key["weight"] = key["outlet"].map(ctl.groupby("outlet").size() / key.groupby("outlet").size())
    return sheet, key


same_target = A.same_target  # lenient target match (agreemint containment), kept for callers


def _model_targets(cell: str) -> list[tuple[str, str, str]]:
    out = []
    for part in str(cell).split(" || "):
        bits = [b.strip() for b in part.split(" | ")]
        if len(bits) == 3 and bits[0]:
            out.append(tuple(bits))
    return out


def score_recall(key: pd.DataFrame, labels: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Recall, precision and agreement of the matched pairs, overall, by group and by outlet.

    Targets are matched leniently with agreemint (stats/agreement.py): one must contain the other as whole words,
    after folding case, punctuation and diacritics; a target repeated in a passage counts once (human_targets,
    model_targets), while human_mentions and model_mentions count every mention listed."""
    lab = labels.copy()
    if "coder" in lab.columns:
        adj = set(lab.loc[lab["coder"] == "adjudicated", "item_id"])
        lab = lab[(lab["coder"] == "adjudicated") | ((lab["coder"] == "A") & ~lab["item_id"].isin(adj))]
    rows = []
    for _, k in key.iterrows():
        human = lab[(lab["item_id"] == k["item_id"]) & (lab["target"].fillna("").astype(str).str.strip() != "")]
        h = list(zip(human["target"].astype(str), human["category_human"], human["polarity_human"]))
        model = _model_targets(k["model_targets"])
        m = A.lenient_matches(h, model)
        rows.append(
            {
                "item_id": k["item_id"],
                "outlet": k["outlet"],
                "group": k["group"],
                "human_mentions": len(h),
                "model_mentions": len(model),
                "human": m["human"],
                "model": m["model"],
                "matched": m["matched"],
                "category_ok": m["category_matched"],
                "polarity_ok": m["polarity_matched"],
            }
        )
    items = pd.DataFrame(rows)

    def summarize(by: list[str]) -> pd.DataFrame:
        out = []
        groups = items.groupby(by) if by else [((), items)]
        for name, g in groups:
            name = name if isinstance(name, tuple) else (name,)
            h, mo, ma = int(g["human"].sum()), int(g["model"].sum()), int(g["matched"].sum())
            r = {**dict(zip(by, name)), "passages": len(g), "human_targets": h, "model_targets": mo, "matched": ma,
                 "human_mentions": int(g["human_mentions"].sum()), "model_mentions": int(g["model_mentions"].sum())}
            for label, k, n in (
                ("recall", ma, h),
                ("precision", ma, mo),
                ("category_agreement", int(g["category_ok"].sum()), ma),
                ("polarity_agreement", int(g["polarity_ok"].sum()), ma),
            ):
                lo, hi = wilson(k, n) if n else (np.nan, np.nan)
                r.update({label: k / n if n else np.nan, f"{label}_low": lo, f"{label}_high": hi})
            r["agreemint"] = A.VERSION
            out.append(r)
        return pd.DataFrame(out)

    by_group = summarize(["group"])
    if set(GROUPS) <= set(items["group"]):
        g = items.groupby("group")[["human", "matched"]].sum()
        lo, hi = (
            newcombe(
                int(g.loc[UNRELIABLE, "matched"]),
                int(g.loc[UNRELIABLE, "human"]),
                int(g.loc[RELIABLE, "matched"]),
                int(g.loc[RELIABLE, "human"]),
            )
            if g["human"].min() > 0
            else (np.nan, np.nan)
        )
        by_group = by_group.assign(recall_diff_low=lo, recall_diff_high=hi)
    return {"recall": summarize([]), "recall_by_group": by_group, "recall_by_outlet": summarize(["outlet", "group"])}


def relative_sensitivity(
    key: pd.DataFrame, labels: pd.DataFrame, cat2macro: dict, unit: str = "ECONOMY", reps: int = 2000, seed: int = 13
) -> pd.DataFrame:
    """How often the model recovers the annotators' targets of one macro-category as that macro-category, by group.

    In the random passages, every target the annotators placed in `unit` counts as found when a target the model
    proposed matches it (same_target), and as found as `unit` when such a target also carries a category of `unit`.
    relative_sensitivity is the listed group's share found as `unit` over the established group's; its interval is
    the 2.5 and 97.5 percentiles over `reps` resamples of the passages within each group."""
    lab = labels.copy()
    if "coder" in lab.columns:
        adj = set(lab.loc[lab["coder"] == "adjudicated", "item_id"])
        lab = lab[(lab["coder"] == "adjudicated") | ((lab["coder"] == "A") & ~lab["item_id"].isin(adj))]
    macro = {str(c).upper(): m for c, m in cat2macro.items()}
    rows = []
    for _, k in key.iterrows():
        model = _model_targets(k["model_targets"])
        human = lab[lab["item_id"] == k["item_id"]]
        for target, category in zip(human["target"].astype(str), human["category_human"].astype(str)):
            if not target.strip() or macro.get(category.strip().upper()) != unit:
                continue
            hits = [m for m in model if same_target(target, m[0])]
            rows.append({"item_id": k["item_id"], "outlet": k["outlet"], "group": k["group"], "found": bool(hits),
                         "found_as_unit": any(macro.get(m[1].upper()) == unit for m in hits)})
    t = pd.DataFrame(rows, columns=["item_id", "outlet", "group", "found", "found_as_unit"])
    if not set(GROUPS) <= set(t["group"]):
        return pd.DataFrame()

    def ratio(d: pd.DataFrame) -> float:
        s = d.groupby("group")["found_as_unit"].mean()
        return float(s[UNRELIABLE] / s[RELIABLE]) if s[RELIABLE] > 0 else np.nan

    passages = {g: [x for _, x in d.groupby("item_id")] for g, d in t.groupby("group")}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(int(reps)):
        parts = []
        for ps in passages.values():
            parts += [ps[i] for i in rng.integers(0, len(ps), len(ps))]
        draws.append(ratio(pd.concat(parts)))
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    out = []
    for g, d in t.groupby("group"):
        found = d["found"].mean()
        out.append({"unit": unit, "group": g, "passages": d["item_id"].nunique(), "outlets": d["outlet"].nunique(),
                    "targets": len(d), "found": found, "found_as_unit": d["found_as_unit"].mean(),
                    "unit_given_found": d["found_as_unit"].sum() / d["found"].sum() if d["found"].sum() else np.nan,
                    "relative_sensitivity": ratio(t), "ci_low": float(lo), "ci_high": float(hi), "resamples": int(reps),
                    "agreemint": A.VERSION})
    return pd.DataFrame(out)


def newcombe(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return (d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))


def _weights(items: pd.DataFrame) -> np.ndarray:
    w = items["weight"] if "weight" in items.columns else pd.Series(1.0, index=items.index)
    return pd.to_numeric(w, errors="coerce").fillna(1.0).to_numpy(float)


krippendorff_nominal = A.krippendorff_nominal  # agreemint


def resolve(labels: pd.DataFrame) -> pd.DataFrame:
    lab = labels.copy()
    if "coder" not in lab.columns:
        lab["coder"] = "A"
    rank = lab["coder"].astype(str).str.lower().map({"adjudicated": 0, "a": 1}).fillna(2)
    lab = lab.assign(_rank=rank).sort_values(["item_id", "_rank"], kind="stable")
    return lab.drop_duplicates("item_id").drop(columns="_rank")


def agreement(key: pd.DataFrame, labels: pd.DataFrame, bootstrap: int = 1000) -> pd.DataFrame:
    """Agreement (agreemint) between the two coders, and between the model and the resolved label, overall and by
    group: Krippendorff's alpha (nominal) with its 95% bootstrap interval, Cohen's kappa, Gwet's AC1, observed."""
    lab = labels.copy()
    if "coder" not in lab.columns:
        lab["coder"] = "A"
    group_of = dict(zip(key["item_id"], key["group"])) if "group" in key.columns else {}
    res = resolve(lab)
    rows = []
    for what in ("category", "polarity"):
        coders = lab[lab["coder"].astype(str).str.upper().isin(["A", "B"])]
        by_coder = {c: dict(zip(g["item_id"], g[f"{what}_human"])) for c, g in coders.groupby(coders["coder"].str.upper())}
        human = dict(zip(res["item_id"], res[f"{what}_human"]))
        model = dict(zip(key["item_id"], key[f"{what}_model"]))
        for g in ("all", *GROUPS):
            def keep(d, g=g):
                return {i: v for i, v in d.items() if g == "all" or group_of.get(i) == g}
            pairs = [("coder A vs coder B", by_coder.get("A", {}), by_coder.get("B", {})), ("model vs human", model, human)]
            for name, a, b in pairs:
                r = A.label_agreement(keep(a), keep(b), bootstrap=bootstrap)
                if r["items"]:
                    rows.append({"label": what, "pair": name, "group": g, **r, "agreemint": A.VERSION})
    return pd.DataFrame(rows)


def confusion(d: pd.DataFrame, what: str, by: str = "group") -> pd.DataFrame:
    x = d[d[f"{what}_human"].fillna("") != ""].assign(w=_weights(d[d[f"{what}_human"].fillna("") != ""]))
    t = (
        x.groupby([by, f"{what}_model", f"{what}_human"])
        .agg(items=("item_id", "size"), weighted=("w", "sum"))
        .reset_index()
        .rename(columns={f"{what}_model": "model", f"{what}_human": "human"})
    )
    return t.assign(label=what)


def accuracy_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for what in ("category", "polarity"):
        x = d[d[f"{what}_human"].fillna("") != ""]
        ok = x[f"{what}_model"] == x[f"{what}_human"]
        per = {}
        for g in GROUPS:
            sel = x["group"] == g
            k, n = int(ok[sel].sum()), int(sel.sum())
            lo, hi = wilson(k, n) if n else (np.nan, np.nan)
            per[g] = (k, n)
            w = _weights(x[sel])
            rows.append(
                {
                    "label": what,
                    "group": g,
                    "items": n,
                    "correct": k,
                    "accuracy": k / n if n else np.nan,
                    "ci_low": lo,
                    "ci_high": hi,
                    "accuracy_weighted": float(np.sum(w * ok[sel].to_numpy()) / np.sum(w)) if n else np.nan,
                }
            )
        (k1, n1), (k2, n2) = per[UNRELIABLE], per[RELIABLE]
        if n1 and n2:
            lo, hi = newcombe(k1, n1, k2, n2)
            rows.append(
                {
                    "label": what,
                    "group": "difference (unreliable - reliable)",
                    "items": n1 + n2,
                    "correct": np.nan,
                    "accuracy": k1 / n1 - k2 / n2,
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )
    return pd.DataFrame(rows)


def by_outlet(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (o, g), x in d.groupby(["outlet", "group"]):
        row = {"outlet": o, "group": g}
        for what in ("category", "polarity"):
            y = x[x[f"{what}_human"].fillna("") != ""]
            ok = (y[f"{what}_model"] == y[f"{what}_human"]).to_numpy()
            w = _weights(y)
            row[f"{what}_items"] = len(y)
            row[f"{what}_accuracy_weighted"] = float(np.sum(w * ok) / np.sum(w)) if len(y) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def ppi_by_unit(d: pd.DataFrame, mentions: pd.DataFrame) -> pd.DataFrame:
    """Prediction-powered negative share per group (all units) and per group and unit; normal 95% intervals."""
    out = []
    lab_all = d[d["polarity_human"].fillna("") != ""]
    units = sorted(set(mentions["unit"])) if "unit" in mentions.columns and "unit" in lab_all.columns else []
    for unit in [None, *units]:
        for g in GROUPS:
            mm = mentions[(mentions["group"] == g) & ((mentions["unit"] == unit) if unit else True)]
            allm = (mm["polarity"] == "negative").astype(float)
            lab = lab_all[(lab_all["group"] == g) & ((lab_all["unit"] == unit) if unit else True)]
            if not len(lab) or not len(allm):
                continue
            err = (
                (lab["polarity_model"] == "negative").astype(float)
                - (lab["polarity_human"] == "negative").astype(float)
            ).to_numpy()
            w = _weights(lab)
            mean_err = float(np.sum(w * err) / np.sum(w))
            n_eff = np.sum(w) ** 2 / np.sum(w**2)
            var_err = float(np.sum(w * (err - mean_err) ** 2) / np.sum(w)) if len(err) > 1 else 0.0
            est = allm.mean() - mean_err
            se = math.sqrt(allm.var(ddof=1) / len(allm) + var_err / n_eff)
            out.append(
                {
                    "unit": unit or "ALL",
                    "group": g,
                    "model_share": allm.mean(),
                    "labelled": len(lab),
                    "correction": -mean_err,
                    "ppi_share": est,
                    "ci_low": est - 1.96 * se,
                    "ci_high": est + 1.96 * se,
                }
            )
    return pd.DataFrame(out)


def corrected_outlets(d: pd.DataFrame, mentions: pd.DataFrame) -> pd.DataFrame:
    lab = d[d["polarity_human"].fillna("") != ""]
    model = (
        mentions.assign(neg=(mentions["polarity"] == "negative").astype(float))
        .groupby("outlet")
        .agg(model_share=("neg", "mean"), mentions=("neg", "size"), group=("group", "first"))
    )
    rows = []
    for o, x in lab.groupby("outlet"):
        if o not in model.index:
            continue
        err = (
            (x["polarity_model"] == "negative").astype(float) - (x["polarity_human"] == "negative").astype(float)
        ).to_numpy()
        w = _weights(x)
        e = float(np.sum(w * err) / np.sum(w))
        rows.append(
            {
                "outlet": o,
                "group": model.loc[o, "group"],
                "mentions": int(model.loc[o, "mentions"]),
                "labelled": len(x),
                "model_share": model.loc[o, "model_share"],
                "mean_error": e,
                "corrected_share": float(np.clip(model.loc[o, "model_share"] - e, 0, 1)),
            }
        )
    return pd.DataFrame(rows)


def corrected_test(d: pd.DataFrame, mentions: pd.DataFrame, n_perm: int, n_boot: int, seed: int) -> pd.DataFrame:
    co = corrected_outlets(d, mentions)
    rows = []
    for col in ("model_share", "corrected_share"):
        c = OutletCounts.from_arrays(
            co[col] * 1000, np.full(len(co), 1000.0), (co["group"] == UNRELIABLE).to_numpy(), co["outlet"].to_numpy()
        )
        r = studentized_permutation_test(c, n_perm, seed, "mean")
        rows.append(
            {"shares": col, "outlets_a": r["outlets_a"], "outlets_b": r["outlets_b"], "diff": r["diff"], "p": r["p"]}
        )
    if len(co) and n_boot:
        lab = d[d["polarity_human"].fillna("") != ""]
        rng = np.random.default_rng(seed)
        groups = {o: x for o, x in lab.groupby("outlet")}
        diffs = []
        for _ in range(int(n_boot)):
            res = pd.concat([x.iloc[rng.integers(0, len(x), len(x))] for x in groups.values()], ignore_index=True)
            cb = corrected_outlets(res, mentions)
            b = cb["group"] == UNRELIABLE
            diffs.append(cb.loc[b, "corrected_share"].mean() - cb.loc[~b, "corrected_share"].mean())
        lo, hi = np.nanquantile(diffs, [0.025, 0.975])
        rows[-1].update(ci_low_labels=float(lo), ci_high_labels=float(hi))
    return pd.DataFrame(rows)


def score(
    key: pd.DataFrame, labels: pd.DataFrame, mentions: pd.DataFrame, n_perm: int = 2000, n_boot: int = 0, seed: int = 13
) -> dict[str, pd.DataFrame]:
    """Every validation table."""
    res = resolve(labels)
    d = key.merge(res[["item_id", "category_human", "polarity_human"]], on="item_id")
    d = d[(d["category_human"].fillna("") != "") | (d["polarity_human"].fillna("") != "")]
    out = {
        "accuracy": accuracy_table(d),
        "accuracy_by_outlet": by_outlet(d),
        "confusion_polarity": confusion(d, "polarity"),
        "confusion_category": confusion(d, "category"),
        "agreement": agreement(key, labels),
        "negative_share_ppi": ppi_by_unit(d, mentions),
    }
    if "outlet" in d.columns and d["outlet"].nunique() >= 4:
        out["corrected_outlets"] = corrected_outlets(d, mentions)
        out["corrected_test"] = corrected_test(d, mentions, n_perm, n_boot, seed)
    return out


def run(ctx: Context) -> dict:
    labels_path = ctx.data.data_dir / LABELS_FILE
    key_path = ctx.data.data_dir / KEY_FILE
    if not labels_path.exists() or not key_path.exists():
        return {"skipped": f"no {LABELS_FILE} (draw the sample with `rona-outlets validation-sample`)"}
    key = pd.read_csv(key_path, dtype=str, keep_default_na=False)
    stale = sorted(set(key["category_model"]) - set(ctx.taxonomy.category_ids))
    if stale:
        return {"skipped": f"{KEY_FILE} has categories the analysed scheme lacks {stale}: draw the sample again"}
    labels = pd.read_csv(labels_path, dtype=str, keep_default_na=False)
    spec = ctx.settings.spec("main")
    m = U.with_units(ctx.data.mentions(ctx.settings.models.primary), ctx.taxonomy, spec)
    v = ctx.settings.validation
    r = score(
        key,
        labels,
        m[m["unit"].isin(set(key["unit"]))],
        min(ctx.settings.outlet_tests.permutations, 5000),
        v.bootstrap,
        ctx.seed,
    )
    rkey, rlab = ctx.data.data_dir / RECALL_KEY_FILE, ctx.data.data_dir / RECALL_LABELS_FILE
    if rkey.exists() and rlab.exists():
        rk = pd.read_csv(rkey, dtype=str, keep_default_na=False)
        rl = pd.read_csv(rlab, dtype=str, keep_default_na=False)
        r.update(score_recall(rk, rl))
        r["relative_sensitivity"] = relative_sensitivity(rk, rl, ctx.taxonomy.cat2macro, seed=ctx.seed)
    for name, t in r.items():
        ctx.store.write(NAME, name, t)
    acc = r["accuracy"]
    return {"scored_items": int(acc.loc[acc["label"] == "polarity", "items"].iloc[:2].sum())}


def missing(ctx: Context) -> str | None:
    if not ctx.data.has(S.MENTIONS, ctx.settings.models.primary):
        return f"no mentions_{ctx.settings.models.primary}.csv"
    return None if (ctx.data.data_dir / LABELS_FILE).exists() else f"no {LABELS_FILE} yet (hand labels, C6)"
