"""RQ2, style: fifteen style features compared with the article and with the outlet as the unit."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from outletwise.effects import cliffs_delta, mann_whitney
from outletwise.multiple import holm
from outletwise.outlet_level import studentized_permutation_values

from rona_outlets.analyses.base import Context
from rona_outlets.outlets import RELIABLE, UNRELIABLE
from rona_outlets.text.normalize import TOKEN_RE, normalize_romanian, python_strings
from rona_outlets.utils.sampling import cap_per_outlet

NAME = "style"
UPPER = "A-ZĂÂÎȘŞȚŢ"
LETTERS = "a-zA-ZăâîșşțţĂÂÎȘŞȚŢ"
FIRST_PERSON = r"\b(eu|noi|meu|mea|mei|mele|nostru|noastră|noastra|noștri|nostri|noastre)\b"
SECOND_PERSON = r"\b(tu|voi|dumneavoastră|dumneavoastra|dumneata|tău|tau|tale|vostru|voastră|voastra)\b"

FEATURES = {
    "words": "Words per article",
    "sentence_len": "Words per sentence",
    "ttr200": "Type-token ratio (first 200 tokens)",
    "caps_per_1k": "All-caps words per 1,000 words",
    "exclam_per_1k": "Exclamation marks per 1,000 words",
    "question_per_1k": "Question marks per 1,000 words",
    "quotes_per_1k": "Quotation marks per 1,000 words",
    "numbers_per_1k": "Numbers per 1,000 words",
    "first_person_per_1k": "First-person pronouns per 1,000 words",
    "second_person_per_1k": "Second-person pronouns per 1,000 words",
    "diacritics_per_100": "Diacritics per 100 letters",
    "cedilla_share": "Share of legacy cedilla letters",
    "title_words": "Words per title",
    "title_caps": "All-caps share of title words",
    "title_punct": "Title ends with ! or ?",
}


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """The fifteen features of every article (columns outlet, group, title, text, word_count)."""
    text, title = python_strings(df["text"]), python_strings(df["title"])
    words = pd.to_numeric(df["word_count"], errors="coerce").clip(lower=1)

    def per_1k(s):
        return 1000 * s / words

    f = pd.DataFrame({"outlet": df["outlet"], "group": df["group"], "words": words})
    f["sentence_len"] = words / text.str.count(r"[.!?]+(?:\s|$)").clip(lower=1)
    f["caps_per_1k"] = per_1k(text.str.count(rf"\b[{UPPER}]{{3,}}\b"))
    f["exclam_per_1k"] = per_1k(text.str.count("!"))
    f["question_per_1k"] = per_1k(text.str.count(r"\?"))
    f["quotes_per_1k"] = per_1k(text.str.count(r"[„”“\"«»]"))
    f["numbers_per_1k"] = per_1k(text.str.count(r"\d+"))
    lower = text.str.lower()
    f["first_person_per_1k"] = per_1k(lower.str.count(FIRST_PERSON))
    f["second_person_per_1k"] = per_1k(lower.str.count(SECOND_PERSON))
    letters = text.str.count(f"[{LETTERS}]").clip(lower=1)
    f["diacritics_per_100"] = 100 * text.str.count("[ăâîșşțţĂÂÎȘŞȚŢ]") / letters
    st = text.str.count("[șțȘȚşţŞŢ]")
    f["cedilla_share"] = (text.str.count("[şţŞŢ]") / st).where(st > 0)

    def ttr(t: str) -> float:
        toks = TOKEN_RE.findall(t.lower())[:200]
        return len(set(toks)) / 200 if len(toks) == 200 else np.nan

    f["ttr200"] = text.map(ttr)
    title_words = title.str.split().str.len().fillna(0)
    f["title_words"] = title_words
    f["title_caps"] = title.str.count(rf"\b[{UPPER}]{{3,}}\b") / title_words.clip(lower=1)
    f["title_punct"] = title.str.strip().str.contains(r"[!?]$", regex=True).astype(float)
    return f[["outlet", "group", *FEATURES]]


def outlet_means(features: pd.DataFrame) -> pd.DataFrame:
    return features.groupby(["group", "outlet"])[list(FEATURES)].mean().reset_index()


def article_effects(features: pd.DataFrame) -> pd.DataFrame:
    """Cliff's delta over articles (> 0: higher in unreliable outlets) and the article medians per group."""
    rows = []
    for col in FEATURES:
        u = features.loc[features["group"] == UNRELIABLE, col].dropna().to_numpy()
        r = features.loc[features["group"] == RELIABLE, col].dropna().to_numpy()
        if len(u) < 2 or len(r) < 2:
            continue
        rows.append(
            {
                "feature": col,
                "name": FEATURES[col],
                "articles_unreliable": len(u),
                "articles_reliable": len(r),
                "article_median_unreliable": float(np.median(u)),
                "article_median_reliable": float(np.median(r)),
                "cliffs_delta": cliffs_delta(u, r),
            }
        )
    return pd.DataFrame(rows)


def outlet_tests(
    means: pd.DataFrame, min_outlets: int = 3, n_perm: int = 10_000, seed: int = 13, exact: bool = False
) -> pd.DataFrame:
    rows = []
    for col in FEATURES:
        u = means.loc[means["group"] == UNRELIABLE, col].dropna()
        r = means.loc[means["group"] == RELIABLE, col].dropna()
        row = {
            "feature": col,
            "name": FEATURES[col],
            "outlets_unreliable": len(u),
            "outlets_reliable": len(r),
            "mean_unreliable": u.mean(),
            "mean_reliable": r.mean(),
            "median_unreliable": u.median(),
            "median_reliable": r.median(),
            "r": np.nan,
            "p": np.nan,
        }
        if len(u) >= min_outlets and len(r) >= min_outlets:
            res = mann_whitney(u, r)
            row.update(r=res["r"], p=res["p"])
            x = np.r_[u.to_numpy(float), r.to_numpy(float)]
            st = studentized_permutation_values(x, np.r_[np.ones(len(u), bool), np.zeros(len(r), bool)], n_perm, seed, exact=exact)
            row.update(mean_diff=st["diff"], mean_se=st["se"], p_student=st["p"])
        rows.append(row)
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t["p"].to_numpy())
    if "p_student" in t:
        t["p_student_holm"] = holm(t["p_student"].to_numpy(dtype=float))
    return t


MAIN = "main sample"


def sensitivity(
    means: pd.DataFrame,
    removals: dict[str, list[str]],
    min_outlets: int,
    n_perm: int = 10_000,
    seed: int = 13,
    exact: bool = False,
) -> pd.DataFrame:
    parts = []
    for name, outlets in removals.items():
        parts.append(
            outlet_tests(means[~means["outlet"].isin(outlets)], min_outlets, n_perm, seed, exact).assign(
                specification=name, removed=", ".join(outlets)
            )
        )
    return pd.concat(parts, ignore_index=True)


def leave_one_out(
    means: pd.DataFrame, min_outlets: int, n_perm: int = 2000, seed: int = 13, exact: bool = False
) -> pd.DataFrame:
    rows = []
    for outlet in means["outlet"]:
        t = outlet_tests(means[means["outlet"] != outlet], min_outlets, n_perm, seed, exact)
        cols = [c for c in ("feature", "r", "p", "p_holm", "mean_diff", "p_student", "p_student_holm") if c in t]
        rows.append(t[cols].assign(left_out=outlet, group=means.loc[means["outlet"] == outlet, "group"].iloc[0]))
    return pd.concat(rows, ignore_index=True)


def variance_decomposition(features: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in FEATURES:
        d = features[["group", "outlet", col]].dropna()
        if d["group"].nunique() < 2:
            continue
        x = d[col].to_numpy(float)
        total = ((x - x.mean()) ** 2).sum()
        if total <= 0:
            continue
        g_mean = d.groupby("group")[col].transform("mean").to_numpy()
        o_mean = d.groupby("outlet")[col].transform("mean").to_numpy()
        rows.append(
            {
                "feature": col,
                "name": FEATURES[col],
                "articles": len(d),
                "between_groups": ((g_mean - x.mean()) ** 2).sum() / total,
                "between_outlets_within_group": ((o_mean - g_mean) ** 2).sum() / total,
                "within_outlets": ((x - o_mean) ** 2).sum() / total,
            }
        )
    return pd.DataFrame(rows)


PRONOUN_FORMS = {
    "first_person_per_1k": (
        "eu",
        "noi",
        "meu",
        "mea",
        "mei",
        "mele",
        "nostru",
        "noastră",
        "noastra",
        "noștri",
        "nostri",
        "noastre",
    ),
    "second_person_per_1k": (
        "tu",
        "voi",
        "dumneavoastră",
        "dumneavoastra",
        "dumneata",
        "tău",
        "tau",
        "tale",
        "vostru",
        "voastră",
        "voastra",
    ),
}
HOMOGRAPHS = {"first_person_per_1k": "noi", "second_person_per_1k": "voi"}


def pronoun_forms(df: pd.DataFrame) -> pd.DataFrame:
    lower = normalize_romanian(python_strings(df["text"])).str.lower()
    words = pd.to_numeric(df["word_count"], errors="coerce").clip(lower=1)
    parts = []
    for feature, forms in PRONOUN_FORMS.items():
        out = pd.DataFrame({"outlet": df["outlet"], "group": df["group"], "words": words})
        for form in forms:
            out[form] = lower.str.count(rf"\b{form}\b")
        agg = out.groupby(["group", "outlet"]).sum(numeric_only=True)
        total = agg[list(forms)].sum(axis=1).replace(0, float("nan"))
        rates = agg[list(forms)].div(agg["words"], axis=0) * 1000
        long = rates.reset_index().melt(id_vars=["group", "outlet"], var_name="form", value_name="per_1k")
        share = (agg[HOMOGRAPHS[feature]] / total).rename("homograph_share").reset_index()
        parts.append(long.merge(share, on=["group", "outlet"]).assign(feature=feature, homograph=HOMOGRAPHS[feature]))
    return pd.concat(parts, ignore_index=True)


def without_homographs(df: pd.DataFrame, min_outlets: int) -> pd.DataFrame:
    """The two pronoun features without their homograph, tested at outlet level like the fifteen."""
    words = pd.to_numeric(df["word_count"], errors="coerce").clip(lower=1)
    lower = normalize_romanian(python_strings(df["text"])).str.lower()
    rows = []
    for feature, forms in PRONOUN_FORMS.items():
        kept = [f for f in forms if f != HOMOGRAPHS[feature]]
        rate = 1000 * lower.str.count(r"\b(" + "|".join(kept) + r")\b") / words
        means = (
            pd.DataFrame({"outlet": df["outlet"], "group": df["group"], "x": rate})
            .groupby(["group", "outlet"])["x"]
            .mean()
            .reset_index()
        )
        u, r = means.loc[means["group"] == UNRELIABLE, "x"], means.loc[means["group"] == RELIABLE, "x"]
        row = {
            "feature": feature,
            "without": HOMOGRAPHS[feature],
            "median_unreliable": u.median(),
            "median_reliable": r.median(),
        }
        if len(u) >= min_outlets and len(r) >= min_outlets:
            row.update(mann_whitney(u, r))
        rows.append(row)
    return pd.DataFrame(rows)


EXCLAMATION_CONTEXTS = {
    "in_quotes": "inside quotation marks (quoted speech)",
    "short_lines": "in short paragraphs (<= 12 words: slogans, promos, captions)",
    "questions": "with a question mark (?! or !?)",
    "repeated": "repeated (!! or more)",
    "body": "elsewhere in the running text",
}
_QUOTED = re.compile(r"[„“\"«][^„“”\"«»]{0,400}?[”\"»]")


def exclamation_contexts(df: pd.DataFrame) -> pd.DataFrame:
    """Where the exclamation marks are, per article: per 1,000 words in each context."""
    rows = []
    for text, words in zip(python_strings(df["text"]), pd.to_numeric(df["word_count"], errors="coerce").clip(lower=1)):
        c = dict.fromkeys(EXCLAMATION_CONTEXTS, 0)
        for para in str(text).split("\n"):
            if "!" not in para:
                continue
            quoted = sum(q.count("!") for q in _QUOTED.findall(para))
            rest = para.count("!") - quoted
            if len(para.split()) <= 12:
                c["short_lines"] += para.count("!")
                continue
            c["in_quotes"] += quoted
            q = len(re.findall(r"\?!|!\?", para))
            r = len(re.findall(r"!{2,}", para))
            c["questions"] += min(q, rest)
            c["repeated"] += min(r, max(rest - q, 0))
            c["body"] += max(rest - q - r, 0)
        rows.append({k: 1000 * v / words for k, v in c.items()})
    out = pd.DataFrame(rows, index=df.index)
    return pd.concat([df[["outlet", "group"]], out], axis=1)


def exclamation_tests(df: pd.DataFrame, min_outlets: int) -> pd.DataFrame:
    """Outlet means of each context and the outlet-level Mann-Whitney test, as for the fifteen features."""
    e = exclamation_contexts(df)
    means = e.groupby(["group", "outlet"])[list(EXCLAMATION_CONTEXTS)].mean().reset_index()
    rows = []
    for ctx_name, label in EXCLAMATION_CONTEXTS.items():
        u, r = means.loc[means["group"] == UNRELIABLE, ctx_name], means.loc[means["group"] == RELIABLE, ctx_name]
        total = max(e[list(EXCLAMATION_CONTEXTS)].to_numpy().sum(), 1e-12)
        row = {
            "context": ctx_name,
            "name": label,
            "median_unreliable": u.median(),
            "median_reliable": r.median(),
            "share_of_marks": e[ctx_name].sum() / total,
        }
        if len(u) >= min_outlets and len(r) >= min_outlets:
            row.update(mann_whitney(u, r))
        rows.append(row)
    t = pd.DataFrame(rows)
    if "p" in t:
        t["p_holm"] = holm(t["p"].to_numpy())
    return t


def run(ctx: Context) -> dict:
    s = ctx.settings.style
    n_perm = ctx.settings.outlet_tests.permutations
    everyone = cap_per_outlet(ctx.data.with_all_outlets().articles(), s.per_outlet, ctx.seed)
    if everyone["group"].nunique() < 2:
        return {"skipped": "needs both groups"}
    feats_all = compute_features(everyone)
    means_all = outlet_means(feats_all)
    df = everyone[~everyone["outlet"].isin(ctx.excluded)]
    feats = feats_all[~feats_all["outlet"].isin(ctx.excluded)]
    means = means_all[~means_all["outlet"].isin(ctx.excluded)]
    removals = {
        MAIN: sorted(ctx.excluded),
        **{name: ctx.registry.select(list(sel), strict=False) for name, sel in s.sensitivity.items()},
    }
    store = ctx.store
    store.write(NAME, "outlet_means", means_all.assign(in_sample=~means_all["outlet"].isin(ctx.excluded)))
    store.write(NAME, "article_effects", article_effects(feats))
    sens = sensitivity(means_all, removals, s.min_outlets, n_perm, ctx.seed, ctx.settings.outlet_tests.exact)
    store.write(NAME, "outlet_tests", sens)
    if s.leave_one_out:
        store.write(NAME, "leave_one_out", leave_one_out(means, s.min_outlets, min(n_perm, 2000), ctx.seed, ctx.settings.outlet_tests.exact))
    store.write(NAME, "variance_decomposition", variance_decomposition(feats))
    store.write(NAME, "pronoun_forms", pronoun_forms(df))
    store.write(NAME, "pronouns_without_homographs", without_homographs(df, s.min_outlets))
    store.write(NAME, "exclamation_contexts", exclamation_tests(df, s.min_outlets))
    main = sens[sens["specification"] == MAIN]
    store.write_json(
        NAME,
        "sample",
        {
            "articles": len(df),
            "per_outlet_cap": s.per_outlet,
            "articles_unreliable": int((df["group"] == UNRELIABLE).sum()),
            "articles_reliable": int((df["group"] == RELIABLE).sum()),
            "excluded_outlets": sorted(ctx.excluded),
        },
    )
    sig = main.loc[main.get("p_student_holm", main["p_holm"]) < 0.05, "feature"].tolist()
    return {"articles": len(df), "holm_significant_typical_outlet": sig}
