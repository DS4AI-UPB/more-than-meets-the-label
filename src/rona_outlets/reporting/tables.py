"""LaTeX rows of the manuscript's tables, from the result files only (``rona-outlets tables``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rona_outlets.config import Settings
from rona_outlets.outlets import RELIABLE, UNRELIABLE
from rona_outlets.reporting.format import integer, is_missing, num, p_value, pct, row, tex_escape
from rona_outlets.results import ResultStore
from rona_outlets.taxonomy import Taxonomy

STYLE_ROWS = {
    "words": ("Words per article", 1),
    "sentence_len": ("Words per sentence", 1),
    "ttr200": ("Type--token ratio (first 200 tokens)", 3),
    "caps_per_1k": ("All-caps words per 1,000 words", 1),
    "exclam_per_1k": ("Exclamation marks per 1,000 words", 2),
    "question_per_1k": ("Question marks per 1,000 words", 2),
    "quotes_per_1k": ("Quotation marks per 1,000 words", 1),
    "numbers_per_1k": ("Numbers per 1,000 words", 1),
    "first_person_per_1k": ("First-person pronouns per 1,000 words", 2),
    "second_person_per_1k": ("Second-person pronouns per 1,000 words", 2),
    "diacritics_per_100": ("Diacritics per 100 letters", 1),
    "cedilla_share": (r"Share of legacy cedilla letters (\ro{ş, ţ})", 3),
    "title_words": ("Words per title", 1),
    "title_caps": ("All-caps share of title words", 3),
    "title_punct": ("Title ends with ! or ?", 3),
}
VARIANT_ROWS = {
    "plain": "As is",
    "masked": "Outlet names masked",
    "normalized": "Outlet names masked, no diacritics",
    "entities": "Outlet names and capitalized words masked",
    "content": "Content words only (function words removed)",
    "function": "Function words only",
    "masked_lead": "Outlet names masked, title and first 300 words",
    "embeddings": "Sentence embeddings (BGE-M3) and logistic regression",
}


TRANSFORMER_NAMES = {
    "bert-base-romanian-cased-v1": "Romanian BERT",
    "RoBERT-base": "RoBERT-base",
    "xlm-roberta-base": "XLM-R base",
}


def transformer_label(variant: str) -> str:
    slug = variant.split(":", 1)[1]
    return f"{TRANSFORMER_NAMES.get(slug, slug)}, fine-tuned"


LABEL = {RELIABLE: "Established", UNRELIABLE: "Listed", "reference": "Reference"}


def paper_r(r) -> float:
    return float("nan") if is_missing(r) else -float(r)


def _r(x) -> str:
    return num(x, 2)


class Tables:
    def __init__(self, store: ResultStore, settings: Settings, taxonomy: Taxonomy):
        self.store, self.s, self.tax = store, settings, taxonomy

    def corpus(self) -> str:
        g = self.store.read("composition", "groups")
        lines = []
        for data, title in (
            ("corpus", "Full corpus"),
            ("annotated", "Articles read by the measuring model"),
            ("with passages", "Articles with at least one selected passage"),
        ):
            part = g[g["data"] == data]
            if not len(part):
                continue
            lines.append(r"\multicolumn{7}{@{}l}{\emph{" + title + r"}} \\")
            for _, r in part.iterrows():
                lines.append(
                    row(
                        [
                            r["group"].capitalize(),
                            integer(r["outlets"]),
                            integer(r["articles"]),
                            num(r["tokens_millions"], 2),
                            integer(r["words_median"]),
                            pct(r["largest_outlet_share"]) + r"\%",
                            num(r["effective_outlets"], 1),
                        ]
                    )
                )
        return "\n".join(lines)

    def baseline(self) -> str:
        t = self.store.read("classification", "summary").set_index(["variant", "evaluation"])
        lines = []
        rows = dict(VARIANT_ROWS)
        rows.update({v: transformer_label(v) for v, _ in t.index if str(v).startswith("transformer:")})
        for v, label in rows.items():
            if (v, "random") not in t.index or (v, "outlets_held_out") not in t.index:
                continue
            a, b = t.loc[(v, "random")], t.loc[(v, "outlets_held_out")]
            lines.append(
                row(
                    [
                        label,
                        f"{num(a['macro_f1_mean'], 3, False)} ({num(a['macro_f1_sd'], 3, False)})",
                        f"{num(b['macro_f1_mean'], 3, False)} ({num(b['macro_f1_sd'], 3, False)})",
                    ]
                )
            )
        lines.append(r"\midrule")
        if self.store.has("classification", "loo_summary"):
            loo = self.store.read_json("classification", "loo_summary")
            lines.append(
                row(
                    [
                        f"Leave-one-outlet-out (pooled, {loo['models']} models)",
                        r"\multicolumn{2}{c}{" + num(loo["pooled_macro_f1"], 3, False) + "}",
                    ]
                )
            )
        if self.store.has("classification", "released_split"):
            rs = self.store.read("classification", "released_split").set_index("split")
            if {"dev", "test"} <= set(rs.index):
                lines.append(
                    row(
                        [
                            "Released split, development / test (balanced accuracy)",
                            r"\multicolumn{2}{c}{"
                            + num(rs.loc["dev", "balanced_accuracy"], 3, False)
                            + " / "
                            + num(rs.loc["test", "balanced_accuracy"], 3, False)
                            + "}",
                        ]
                    )
                )
        if self.store.has("classification", "outlet_identification_plain"):
            oi = self.store.read_json("classification", "outlet_identification_plain")
            lines.append(
                row(
                    [
                        f"Outlet identification among {oi['outlets']} outlets (accuracy)",
                        r"\multicolumn{2}{c}{"
                        + num(oi["accuracy"], 3, False)
                        + " (most frequent outlet: "
                        + num(oi["majority"], 3, False)
                        + ")}",
                    ]
                )
            )
        return "\n".join(lines)

    def _classifier_label(self, v: str) -> str:
        return VARIANT_ROWS.get(v, transformer_label(v) if str(v).startswith("transformer:") else v)

    def classification_extra(self) -> str:
        t = self.store.read("classification", "summary").set_index(["variant", "evaluation"])
        lines = []
        for v in dict.fromkeys(t.index.get_level_values(0)):
            if (v, "random") not in t.index or (v, "outlets_held_out") not in t.index:
                continue
            a, b = t.loc[(v, "random")], t.loc[(v, "outlets_held_out")]
            lines.append(
                row(
                    [
                        self._classifier_label(v),
                        num(a.get("auroc"), 3, False),
                        num(b.get("auroc"), 3, False),
                        num(b.get("auprc"), 3, False),
                        f"{num(b.get(f'outlet_recall_{UNRELIABLE}'), 3, False)} / "
                        f"{num(b.get(f'outlet_recall_{RELIABLE}'), 3, False)}",
                        num(b.get("outlet_accuracy"), 3, False),
                    ]
                )
            )
        if self.store.has("classification", "loo_summary"):
            loo = self.store.read_json("classification", "loo_summary")
            if "outlet_accuracy" in loo:
                lines.append(r"\midrule")
                lines.append(
                    row(
                        [
                            "Leave-one-outlet-out (lexical, as is)",
                            "--",
                            num(loo.get("auroc"), 3, False),
                            num(loo.get("auprc"), 3, False),
                            f"{num(loo.get(f'outlet_recall_{UNRELIABLE}'), 3, False)} / "
                            f"{num(loo.get(f'outlet_recall_{RELIABLE}'), 3, False)}",
                            num(loo.get("outlet_accuracy"), 3, False),
                        ]
                    )
                )
        return "\n".join(lines)

    def style(self) -> str:
        t = self.store.read("style", "outlet_tests")
        main = "main sample" if "main sample" in set(t["specification"]) else "all outlets"
        t = t[t["specification"] == main].set_index("feature")
        d = self.store.read("style", "article_effects").set_index("feature")
        lines = []
        for f, (label, digits) in STYLE_ROWS.items():
            if f not in t.index:
                continue
            r = t.loc[f]
            lines.append(
                row(
                    [
                        label,
                        num(r["mean_unreliable"], digits),
                        num(r["mean_reliable"], digits),
                        num(d.loc[f, "cliffs_delta"], 3, False) if f in d.index else "--",
                        num(r.get("mean_diff"), digits),
                        p_value(r.get("p_student")),
                        p_value(r.get("p_student_holm")),
                    ]
                )
            )
        return "\n".join(lines)

    def _mde(self, unit: str, measure: str) -> str:
        if self.store.has("calibration", "tests"):
            c = self.store.read("calibration", "tests")
            x = c[(c["unit"] == unit) & (c["measure"] == measure)]
            if len(x) and "mde_typical" in x:
                v = x["mde_typical"].iloc[0]
                if not is_missing(v):
                    return r"$>$" + pct(self.s.calibration.mde_max, 0) if np.isinf(float(v)) else pct(v, 0)
        return "--"

    def _calibration_row(self, unit: str, measure: str):
        if not self.store.has("calibration", "tests"):
            return None
        c = self.store.read("calibration", "tests")
        x = c[(c["unit"] == unit) & (c["measure"] == measure)]
        return x.iloc[0] if len(x) else None

    def _liberal(self, unit: str, measure: str) -> str:
        r = self._calibration_row(unit, measure)
        size = None if r is None else r.get("size_studentized_mean")
        return r"$^{\S}$" if not is_missing(size) and float(size) > 1.5 * self.s.calibration.alpha else ""

    def _typical(self, r) -> str:
        lo, hi = r.get("mean_ci_low"), r.get("mean_ci_high")
        eq = not is_missing(lo) and not is_missing(hi) and -self.s.power.sesoi < lo and hi < self.s.power.sesoi
        return f"{pct(r.get('mean_diff'))} [{pct(lo)}, {pct(hi)}]" + (r"$^{\dagger}$" if eq else "")

    def _group_means(self, counts: pd.DataFrame, unit: str, k: str, n: str, min_n: int) -> tuple[float, float]:
        x = counts[(counts["unit"] == unit) & (counts[n] >= min_n)]
        sh = x[k] / x[n]
        return float(sh[x["group"] == RELIABLE].mean()), float(sh[x["group"] == UNRELIABLE].mean())

    def topics(self, spec: str = "main") -> str:
        t = self.store.read("topics", f"{spec}_tests").set_index("unit")
        counts = self.store.read("topics", f"{spec}_outlet_counts")
        min_n = self.s.spec(spec).min_outlet_articles
        lines = []
        for unit, r in t.iterrows():
            ma, mb = self._group_means(counts, unit, "in_unit", "articles", min_n)
            name = self.tax.short(unit) + (r"$^{a}$" if unit in self.tax.residual else "")
            lines.append(
                row(
                    [
                        name,
                        pct(r.get(f"share_{RELIABLE}")),
                        pct(r.get(f"share_{UNRELIABLE}")),
                        pct(ma),
                        pct(mb),
                        self._typical(r),
                        p_value(r.get("p_mean_student_holm")) + self._liberal(unit, "article share"),
                        pct(r.get("pooled_diff")),
                        p_value(r.get("p_pooled_student_holm")),
                        self._mde(unit, "article share"),
                    ]
                )
            )
        return "\n".join(lines)

    def tone(self, main: str = "main", strict: str = "strict") -> str:
        t = self.store.read("tone", f"{strict}_tests").set_index("unit")
        counts = self.store.read("tone", f"{strict}_outlet_counts")
        min_n = self.s.spec(strict).min_outlet_mentions
        lines = []
        for unit, r in t.iterrows():
            ma, mb = self._group_means(counts, unit, "negative", "mentions", min_n)
            lines.append(
                row(
                    [
                        self.tax.short(unit),
                        pct(r.get("mention_share_a")),
                        pct(r.get("mention_share_b")),
                        pct(ma),
                        pct(mb),
                        self._typical(r),
                        p_value(r.get("p_mean_student_holm")) + self._liberal(unit, "negative share"),
                        pct(r.get("pooled_diff")),
                        p_value(r.get("p_pooled_student_holm")),
                        self._mde(unit, "negative share"),
                    ]
                )
            )
        return "\n".join(lines)

    def _two_estimands(self, r, scale: float = 100.0, digits: int = 1) -> list[str]:

        def f(x):
            return num(scale * float(x), digits) if not is_missing(x) else "--"

        return [
            f"{f(r.get('mean_diff'))} [{f(r.get('mean_ci_low'))}, {f(r.get('mean_ci_high'))}]",
            p_value(r.get("p_mean_student_holm")),
            f(r.get("pooled_diff")),
            p_value(r.get("p_pooled_student_holm")),
        ]

    def unsupervised(self) -> str:
        t = self.store.read("unsupervised", "tests")
        holm_p = {}
        if self.store.has("primary", "tests"):
            pr = self.store.read("primary", "tests")
            pr = pr[pr["family"] == "unsupervised/tests"]
            holm_p = dict(zip(pr["hypothesis"], pr["p_holm_family"]))
        lines = []
        for _, r in t.iterrows():
            lines.append(
                row(
                    [
                        tex_escape(r["representation"]),
                        integer(r["outlets"]),
                        num(r["r2"], 3, False),
                        p_value(r["p_permanova"]),
                        p_value(r.get("p_welch_wd")),
                        p_value(holm_p.get(r["representation"])),
                        f"{num(r['dispersion_b'], 3)} / {num(r['dispersion_a'], 3)}",
                        p_value(r["p_permdisp"]),
                        num(r["same_group_neighbour"], 2, False),
                        p_value(r["p_assortativity"]),
                        f"{num(r['average_ari'], 3, False)} / {num(r['spectral_ari'], 3, False)}",
                        f"{p_value(r['average_p'])} / {p_value(r['spectral_p'])}",
                    ]
                )
            )
        return "\n".join(lines)

    def clustering(self) -> str:
        c = self.store.read("robustness", "clustering")
        g = self.store.read("robustness", "glmm") if self.store.has("robustness", "glmm") else pd.DataFrame()
        lines = []
        for _, r in c.iterrows():
            x = g[(g["unit"] == r["unit"]) & (g["measure"] == r["measure"])] if len(g) else g
            orr = (
                f"{num(x['odds_ratio'].iloc[0], 2)} [{num(x['ci_low'].iloc[0], 2)}, {num(x['ci_high'].iloc[0], 2)}]"
                if len(x)
                else "--"
            )
            lines.append(
                row(
                    [
                        self.tax.short(r["unit"]),
                        r["measure"],
                        num(r["icc"], 3, False),
                        integer(r["design_effect"]),
                        integer(r["effective_units"]),
                        p_value(r["p_wild"]),
                        p_value(r["p_wild_holm"]),
                        orr,
                        p_value(x["p_lrt_holm"].iloc[0]) if len(x) else "--",
                    ]
                )
            )
        return "\n".join(lines)

    def betabinomial(self) -> str:
        t = self.store.read("robustness", "betabinomial")
        return "\n".join(
            row(
                [
                    self.tax.short(r["unit"]),
                    r["measure"],
                    f"{integer(r['outlets_a'])} / {integer(r['outlets_b'])}",
                    num(r["icc_a"], 3, False),
                    num(r["icc_b"], 3, False),
                    f"{pct(r['diff'])} [{pct(r['ci_low'])}, {pct(r['ci_high'])}]",
                    p_value(r["p"]),
                    p_value(r["p_holm"]),
                    p_value(r.get("p_boot")),
                    p_value(r.get("p_boot_holm")),
                ]
            )
            for _, r in t.iterrows()
        )

    def fixed_outlets(self) -> str:
        if not self.store.has("robustness", "fixed_outlets"):
            return "% the fixed-outlet check has not run"
        t = self.store.read("robustness", "fixed_outlets")
        prim = {}
        for name, measure in (("topics", "article share"), ("tone", "negative share")):
            f = "main_tests" if name == "topics" else "strict_tests"
            if self.store.has(name, f):
                x = self.store.read(name, f)
                col = "p_mean_student_holm" if name == "topics" else "p_mean_student_holm"
                if col in x:
                    prim.update({(u, measure): v for u, v in zip(x["unit"], x[col])})
        return "\n".join(
            row(
                [
                    self.tax.short(r["unit"]),
                    r["measure"],
                    f"{integer(r['outlets_a'])} / {integer(r['outlets_b'])}",
                    pct(r["diff"]),
                    pct(r["se_within"], 2),
                    p_value(r["p"]),
                    p_value(r["p_holm"]),
                    p_value(prim.get((r["unit"], r["measure"]))),
                ]
            )
            for _, r in t.iterrows()
        )

    def thresholds(self) -> str:
        """Macro-category | measure | per minimum number of units: outlets E / L, typical-outlet difference, Holm p."""
        if not self.store.has("robustness", "thresholds"):
            return "% the threshold check has not run"
        t = self.store.read("robustness", "thresholds")
        mins = sorted(t["min_units"].unique())
        lines = []
        for (unit, measure), x in t.groupby(["unit", "measure"], sort=False):
            cells = [self.tax.short(unit), measure]
            for k in mins:
                y = x[x["min_units"] == k]
                if not len(y):
                    cells += ["--", "--", "--"]
                    continue
                r = y.iloc[0]
                outlets = f"{integer(r['outlets_a'])} / {integer(r['outlets_b'])}"
                cells += [outlets, pct(r["effect"]), p_value(r["p_holm"])]
            lines.append(row(cells))
        return "\n".join(lines)

    def tipping(self) -> str:
        if not self.store.has("robustness", "tipping"):
            return "% the tipping-point check has not run"
        t = self.store.read("robustness", "tipping")
        return "\n".join(
            row(
                [
                    self.tax.short(r["unit"]),
                    r["measure"],
                    pct(r["diff"]),
                    p_value(r["p"]),
                    num(r["r_zero"], 2),
                    num(r.get("r_not_significant"), 3),
                ]
            )
            for _, r in t.iterrows()
        )

    def selection_topics(self) -> str:
        if not self.store.has("selection", "topics"):
            return "% the topic check of the selection has not run"
        t = self.store.read("selection", "topics")
        t = t[t["unit"] != "ALL"]
        lines = []
        for _, r in t.iterrows():
            lines.append(
                row(
                    [
                        self.tax.short(r["unit"]),
                        integer(r["articles"]),
                        num(r["agreement"], 2, False),
                        num(r["outlet_corr"], 2, False),
                        pct(r["diff_selected"]),
                        p_value(r["p_selected_holm"]),
                        pct(r["diff_random"]),
                        p_value(r["p_random_holm"]),
                    ]
                )
            )
        return "\n".join(lines)

    def calibration_tails(self) -> str:
        t = self.store.read("calibration", "tests")
        cols = []
        for test in ("studentized_mean", "cr2_mean", "betabinomial"):
            cols += [f"size_{test}", f"size_{test}_0.01", f"size_{test}_0.005"]
        if not all(c in t.columns for c in cols):
            return "% the calibration has not recorded the small alphas yet"
        return "\n".join(
            row([self.tax.short(r["unit"]), r["measure"], *[num(r[c], 3, False) for c in cols]])
            for _, r in t.iterrows()
        )

    def simstudy_tails(self) -> str:
        if not self.store.has("simstudy", "tails"):
            return "% the tail simulation has not run"
        t = self.store.read("simstudy", "tails")
        cols = [c for c in t.columns if c.startswith("reject_")]
        w = t.groupby(["ratio", "volume_sd"])[cols].max()
        order = [f"reject_{x}_{a:g}" for x in ("studentized_mean", "cr2_mean") for a in (0.05, 0.01, 0.005)]
        lines = [
            row([num(ratio, 0), "unequal" if vsd > 0 else "equal", *[num(r.get(c), 4, False) for c in order]])
            for (ratio, vsd), r in w.iterrows()
        ]
        return "\n".join(lines)

    def simstudy_bootstrap(self) -> str:
        if not self.store.has("simstudy", "bootstrap_lrt"):
            return "% the bootstrap simulation has not run"
        t = self.store.read("simstudy", "bootstrap_lrt")
        names = {"beta": "Beta", "logitnormal": "Logit-normal", "mixture": "Skewed mixture"}
        return "\n".join(
            row(
                [
                    self._design(r),
                    num(r["ratio"], 0),
                    names.get(r["dist"], r["dist"]),
                    num(r["reject_betabinomial_chi2"], 3, False),
                    num(r["reject_betabinomial_bootstrap"], 3, False),
                ]
            )
            for _, r in t.sort_values(["m_a", "ratio", "dist"]).iterrows()
        )

    def month_adjusted(self) -> str:
        if not self.store.has("robustness", "month_adjusted"):
            return "% the month-adjusted check has not run (no articles.csv with dates)"
        t = self.store.read("robustness", "month_adjusted")
        return "\n".join(
            row(
                [
                    self.tax.short(r["unit"]),
                    r["measure"],
                    f"{integer(r['outlets_a'])} / {integer(r['outlets_b'])}",
                    pct(r["effect"]),
                    p_value(r["p"]),
                    p_value(r["p_holm"]),
                    pct(r["effect_pooled"]),
                    p_value(r["p_pooled_holm"]),
                ]
            )
            for _, r in t.iterrows()
        )

    def jackknife(self) -> str:
        j = self.store.read("robustness", "jackknife")
        return "\n".join(
            row(
                [
                    self.tax.short(r["unit"]),
                    r["measure"],
                    pct(r["effect"]),
                    p_value(r["p_holm"]),
                    f"{integer(r['runs_holm_significant'])} of {integer(r['runs'])}",
                    f"{p_value(r['max_p_holm'], 'two')} (\\ro{{{r['max_p_holm_without']}}})",
                    integer(r["sign_changes"]),
                ]
            )
            for _, r in j.iterrows()
        )

    def leave_two_out(self) -> str:
        t = self.store.read("robustness", "leave_two_out")
        return "\n".join(
            row(
                [
                    self.tax.short(r["unit"]),
                    r["measure"],
                    pct(r["effect"]),
                    p_value(r["p"]),
                    f"{integer(r['pairs_p_below_05'])} of {integer(r['pairs'])}",
                    p_value(r["max_p"]),
                    tex_escape(str(r["max_p_without"])),
                    integer(r["sign_changes"]),
                ]
            )
            for _, r in t.iterrows()
        )

    def group_definitions(self) -> str:
        g = self.store.read("robustness", "group_definitions")
        lines = []
        for d in dict.fromkeys(g["definition"]):
            x = g[g["definition"] == d]
            outlets = f"{integer(x['outlets_a'].max())} / {integer(x['outlets_b'].max())}"
            cells = [tex_escape(d[:1].upper() + d[1:]), outlets]
            for measure in ("article share", "negative share"):
                y = x[x["measure"] == measure]
                typ = [self.tax.short(u) for u in y.loc[y["p_holm"] < 0.05, "unit"]]
                poo = [self.tax.short(u) for u in y.loc[y["p_pooled_holm"] < 0.05, "unit"]]
                cells.append(("; ".join(typ) or "none") + (f" [{'; '.join(poo)}]" if poo else ""))
            lines.append(row(cells))
        return "\n".join(lines)

    def selection(self) -> str:
        if not self.store.has("selection", "tests"):
            return "% the selection analysis was skipped (no random control passages)"
        t = self.store.read("selection", "tests")
        # on the common outlet set (enough mentions in both passage types) the selection effect equals the
        # difference of the two columns; older result files have only the per-passage-type sets
        c = "_common" if "diff_selected_common" in t.columns else ""
        return "\n".join(
            row(
                [
                    "All macro-categories" if r["unit"] == "ALL" else self.tax.short(r["unit"]),
                    f"{pct(r['diff_random' + c])} [{pct(r['ci_low_random' + c])}, {pct(r['ci_high_random' + c])}]",
                    f"{pct(r['diff_selected' + c])} [{pct(r['ci_low_selected' + c])}, {pct(r['ci_high_selected' + c])}]",
                    pct(r["did"]),
                    p_value(r["p_did"]),
                    p_value(r.get("p_did_holm")),
                ]
            )
            for _, r in t.iterrows()
        )

    @staticmethod
    def _raw(x) -> str:
        if is_missing(x):
            return "--"
        a = abs(float(x))
        return num(x, 1 if a >= 10 else 2 if a >= 1 else 3)

    THEME_SYSTEMS = {
        "categories": "Categories",
        "targets": "Target themes",
        "bertopic": "BERTopic-style",
        "lda": "LDA",
        "nmf": "NMF",
    }

    def themes_significant(self) -> str:
        lines = []
        for system, name in self.THEME_SYSTEMS.items():
            if not self.store.has("themes", f"{system}_tests"):
                continue
            t = self.store.read("themes", f"{system}_tests")
            for m, label in (("topic", "share"), ("tone", "negative share")):
                col = f"{m}_p_mean_student_holm"
                if col not in t.columns:
                    continue
                for _, r in t[t[col] < 0.05].iterrows():
                    x = {k[len(m) + 1 :]: v for k, v in r.items() if k.startswith(f"{m}_")}
                    theme = tex_escape(str(r["label"]))
                    theme = theme if system == "categories" else rf"\ro{{{theme}}}"
                    lines.append(
                        row(
                            [
                                name,
                                theme,
                                label,
                                f"{integer(x['outlets_a'])} / {integer(x['outlets_b'])}",
                                *self._two_estimands(x),
                            ]
                        )
                    )
        return "\n".join(lines)

    def primary(self) -> str:
        """Family | hypothesis | effect | p | Holm within the family | Holm across all | Benjamini-Hochberg."""
        t = self.store.read("primary", "tests")
        fam = {
            "style/outlet_tests": "Style",
            "topics/main_tests": "Topics",
            "tone/strict_tests": "Tone",
            "themes/bertopic_tests": "Topics (BERTopic)",
            "unsupervised/tests": "Separation",
        }
        lines = []
        for _, r in t.iterrows():
            label = r["label"] if isinstance(r["label"], str) and r["label"] else r["hypothesis"]
            if r["family"].startswith("topics") or r["family"].startswith("tone"):
                label = self.tax.short(r["hypothesis"])
            if r["effect_measure"] == "r2":
                eff = num(r["effect"], 3, False)
            else:
                eff = self._raw(r["effect"]) if r["family"] == "style/outlet_tests" else pct(r["effect"])
            lines.append(
                row(
                    [
                        fam.get(r["family"], tex_escape(r["family"])),
                        tex_escape(str(label)),
                        eff,
                        p_value(r["p"]),
                        p_value(r["p_holm_family"]),
                        p_value(r["p_holm_all"]),
                        p_value(r["p_bh_all"]),
                    ]
                )
            )
        return "\n".join(lines)

    def calibration_designs(self) -> str:
        t = self.store.read("calibration", "tests")
        cols = [f"size_studentized_mean{x}" for x in ("", "_variance", "_at_a", "_at_b", "_dispersed")]
        cols += [f"size_permutation_pooled{x}" for x in ("", "_variance", "_dispersed")]
        return "\n".join(
            row([self.tax.short(r["unit"]), r["measure"], *[num(r.get(c), 3, False) for c in cols]])
            for _, r in t.iterrows()
        )

    def agreement(self) -> str:
        t = self.store.read("agreement", "pairs")
        if "articles" not in t.columns:
            return "% agreement predates the restriction to the common articles: `rona-outlets run --only agreement`"
        if "category_agreement" not in t.columns:
            return "% agreement predates agreemint: `rona-outlets run --only agreement`"
        lab = {"all": "All passages", RELIABLE: "Established outlets", UNRELIABLE: "Listed outlets"}
        return "\n".join(
            row(
                [
                    lab.get(r["passages_of"], r["passages_of"]),
                    integer(r["passages"]),
                    integer(r["targets_a"]),
                    integer(r["targets_b"]),
                    num(r["unlabeled_f1"], 3, False),
                    num(r["labeled_f1"], 3, False),
                    num(r["category_agreement"], 3, False),
                    num(r["polarity_agreement"], 3, False),
                ]
            )
            for _, r in t.iterrows()
        )

    def listed_sites(self) -> str:
        path = Path(self.s.root) / "config" / "listed_sites_2017.csv"
        if not path.exists():
            return "% config/listed_sites_2017.csv not found"
        t = pd.read_csv(path, dtype=str, keep_default_na=False)
        todo = r"\pending{to complete}"
        return "\n".join(
            row(
                [
                    r["rank_in_list"],
                    f"\\ro{{{tex_escape(r['domain'])}}}",
                    todo if r["status"] == "to complete" else tex_escape(r["status"]),
                    "" if r["status"] == "to complete" else tex_escape(r["reason"]),
                ]
            )
            for _, r in t.iterrows()
        )

    def variance_partition(self) -> str:
        t = self.store.read("robustness", "variance_partition")
        lines = []
        for unit in dict.fromkeys(t["unit"]):
            cells = [self.tax.short(unit)]
            for measure in ("article share", "negative share"):
                x = t[(t["unit"] == unit) & (t["measure"] == measure)]
                if not len(x):
                    cells += ["--", "--"]
                    continue
                r = x.iloc[0]
                cells.append(
                    f"{num(r['group_share'], 2, False)} [{num(r['group_share_low'], 2, False)}, "
                    f"{num(r['group_share_high'], 2, False)}]"
                )
                cells.append(num(r["standardized_difference"], 2))
            lines.append(row(cells))
        return "\n".join(lines)

    def variance_partition_balanced(self) -> str:
        t = self.store.read("robustness", "variance_partition")

        def iv(r, k, d=2):
            return (
                f"{num(r[k], d, False)} [{num(r[k + '_low'], d, False)}, {num(r[k + '_high'], d, False)}]"
                if d == 2
                else f"{num(r[k], 2)} [{num(r[k + '_low'], 2)}, {num(r[k + '_high'], 2)}]"
            )

        return "\n".join(
            row(
                [
                    self.tax.short(r["unit"]),
                    r["measure"],
                    f"{integer(r['outlets_a'])} / {integer(r['outlets_b'])}",
                    iv(r, "group_share"),
                    iv(r, "group_share_balanced"),
                    iv(r, "standardized_difference", 1),
                ]
            )
            for _, r in t.iterrows()
        )

    def calibration(self) -> str:
        t = self.store.read("calibration", "tests")
        cols = (
            "permutation_pooled",
            "studentized_pooled",
            "cr2_pooled",
            "wild_pooled",
            "permutation_mean",
            "studentized_mean",
            "cr2_mean",
            "betabinomial",
            "mann_whitney",
        )
        lines = []
        for _, r in t.iterrows():
            mde = r.get("mde_typical")
            lines.append(
                row(
                    [self.tax.short(r["unit"]), r["measure"]]
                    + [num(r.get(f"size_{c}"), 3, False) for c in cols]
                    + [p_value(r.get("p_studentized_mean")), p_value(r.get("pcal_studentized_mean"))]
                    + ["--" if is_missing(mde) else (r"$>$30" if np.isinf(float(mde)) else pct(mde, 0))]
                )
            )
        return "\n".join(lines)

    SIM_TESTS = (
        "permutation_pooled",
        "studentized_pooled",
        "cr2_pooled",
        "wild_pooled",
        "permutation_mean",
        "studentized_mean",
        "cr2_mean",
        "betabinomial",
        "glmm",
        "mann_whitney",
    )

    @staticmethod
    def _design(r) -> str:
        return f"{integer(r['m_a'])} / {integer(r['m_b'])}"

    def simstudy_size(self) -> str:
        if not self.store.has("simstudy", "grid"):
            return "% the simulation study has not run (rona-outlets run --only simstudy)"
        from outletwise.simstudy import own_null_sizes

        o = own_null_sizes(self.store.read("simstudy", "grid"))
        keys = ["m_a", "m_b", "ratio", "volume_sd"]
        w = o.groupby(keys + ["test"])["size_own"].max().unstack("test")
        lines = []
        for idx, r in w.iterrows():
            d = dict(zip(keys, idx))
            lines.append(
                row(
                    [self._design(d), num(d["ratio"], 0), "unequal" if d["volume_sd"] > 0 else "equal"]
                    + [num(r.get(t), 3, False) for t in self.SIM_TESTS]
                )
            )
        return "\n".join(lines)

    def simstudy_estimands(self) -> str:
        if not self.store.has("simstudy", "grid"):
            return "% the simulation study has not run (rona-outlets run --only simstudy)"
        g = self.store.read("simstudy", "grid")
        g = g[(g["dist"] == "beta") & (g["volume_sd"] > 0) & (g["rho"] != 0) & (g["ratio"] != 1)]
        lines = []
        for _, x in g.groupby(["m_a", "m_b", "ratio", "rho"]):
            t, q = x[x["scenario"] == "typical_null"], x[x["scenario"] == "pooled_null"]
            if t.empty or q.empty:
                continue
            t, q = t.iloc[0], q.iloc[0]
            rates = [num(t[c], 3, False) for c in ("reject_studentized_pooled", "reject_cr2_pooled")]
            typical_tests = ("reject_studentized_mean", "reject_cr2_mean", "reject_betabinomial")
            rates_q = [num(q[c], 3, False) for c in typical_tests]
            lines.append(
                row(
                    [
                        self._design(t),
                        num(t["ratio"], 0),
                        num(t["rho"], 1, False),
                        pct(t["true_pooled"]),
                        *rates,
                        pct(q["true_typical"]),
                        *rates_q,
                    ]
                )
            )
        return "\n".join(lines)

    def simstudy_power(self) -> str:
        if not self.store.has("simstudy", "grid"):
            return "% the simulation study has not run (rona-outlets run --only simstudy)"
        g = self.store.read("simstudy", "grid")
        g = g[(g["scenario"] == "alternative") & (g["volume_sd"] > 0) & (g["rho"] == 0)]
        cols = [
            "reject_studentized_mean",
            "reject_cr2_mean",
            "reject_betabinomial",
            "reject_mann_whitney",
            "cover_studentized_mean",
            "cover_welch",
            "cover_bootstrap_mean",
            "cover_betabinomial",
            "cover_cr2_pooled",
            "cover_bootstrap_pooled",
        ]
        m = g.groupby(["m_a", "m_b", "ratio"])[[c for c in cols if c in g.columns]].mean()
        lines = []
        for (m_a, m_b, ratio), r in m.iterrows():
            lines.append(
                row([f"{integer(m_a)} / {integer(m_b)}", num(ratio, 0)] + [num(r.get(c), 3, False) for c in cols])
            )
        return "\n".join(lines)

    def simstudy_calibrated(self) -> str:
        if not self.store.has("simstudy", "calibrated"):
            return "% the simulation study has not run (rona-outlets run --only simstudy)"
        t = self.store.read("simstudy", "calibrated")
        names = {"beta": "Beta", "logitnormal": "Logit-normal", "mixture": "Skewed mixture"}
        return "\n".join(
            row(
                [
                    self._design(r),
                    num(r["ratio"], 0),
                    names.get(r["dist"], r["dist"]),
                    num(r["reject_studentized_mean"], 3, False),
                    num(r["reject_calibrated"], 3, False),
                ]
            )
            for _, r in t.sort_values(["m_a", "ratio", "dist"]).iterrows()
        )

    def models(self) -> str:
        e = self.store.read("models", "effects")
        sources = list(dict.fromkeys(e["source"]))
        lines = []
        for unit in dict.fromkeys(e["unit"]):
            cells = [self.tax.short(unit)]
            for measure in ("article share", "negative share"):
                for src in sources:
                    x = e[(e["unit"] == unit) & (e["source"] == src) & (e["measure"] == measure)]
                    if not len(x):
                        cells.append("--")
                        continue
                    r = x.iloc[0]
                    cells.append(pct(r["effect"]) + (r"$^{*}$" if bool(r["significant"]) else ""))
            lines.append(row(cells))
        return "\n".join(lines)

    def outlets(self, words: int = 6) -> str:
        prof = self.store.read("composition", "outlets_corpus")
        ho = self.store.read("classification", "heldout_per_outlet")
        ho = ho[ho["variant"] == "plain"].set_index("outlet")["accuracy"]
        loo = (
            self.store.read("classification", "loo_per_outlet").set_index("outlet")["accuracy"]
            if self.store.has("classification", "loo_per_outlet")
            else pd.Series(dtype=float)
        )
        sig = (
            self.store.read("vocabulary", "signature_terms").set_index("outlet")["signature_words"]
            if self.store.has("vocabulary", "signature_terms")
            else pd.Series(dtype=str)
        )
        lines = []
        for _, r in prof.sort_values(["group", "articles"], ascending=[True, False]).iterrows():
            o = r["outlet"]
            w = ", ".join(str(sig.get(o, "")).split(", ")[:words])
            lines.append(
                row(
                    [
                        LABEL.get(r["group"], str(r["group"]).capitalize()),
                        r"\ro{" + tex_escape(o) + "}",
                        integer(r["articles"]),
                        integer(r["median_words"]),
                        "--" if is_missing(r["months"]) else integer(r["months"]),
                        pct(ho.get(o)),
                        pct(loo.get(o)),
                        r"\ro{" + tex_escape(w) + "}",
                    ]
                )
            )
        return "\n".join(lines)

    def words(self, n: int = 20) -> str:
        t = self.store.read("vocabulary", "distinctive_terms")
        t = t[t["outlets"] >= self.s.vocabulary.min_outlets]
        u = t.sort_values("z", ascending=False).head(n).reset_index(drop=True)
        r = t.sort_values("z").head(n).reset_index(drop=True)
        return "\n".join(
            row(
                [
                    r"\ro{" + tex_escape(a["term"]) + "}",
                    num(a["z"], 1),
                    integer(a["outlets"]),
                    r"\ro{" + tex_escape(b["term"]) + "}",
                    num(b["z"], 1),
                    integer(b["outlets"]),
                ]
            )
            for (_, a), (_, b) in zip(u.iterrows(), r.iterrows())
        )

    def neighbours(self) -> str:
        nn = self.store.read("vocabulary", "neighbours")
        lines = []
        for o, g in nn[nn["group"] == UNRELIABLE].groupby("outlet"):
            cells = ", ".join(
                r"\ro{"
                + tex_escape(x["neighbour"])
                + "} ("
                + ("L" if x["neighbour_group"] == UNRELIABLE else "E")
                + ", "
                + num(x["js_distance"], 3, False)
                + ")"
                for _, x in g.sort_values("rank").iterrows()
            )
            lines.append(row([r"\ro{" + tex_escape(o) + "}", cells]))
        return "\n".join(lines)

    def folds(self) -> str:
        f = self.store.read("classification", "heldout_folds")
        f = f[f["variant"] == "plain"]
        return "\n".join(
            row(
                [
                    integer(r["fold"]),
                    num(r["macro_f1"], 3, False),
                    integer(r["articles"]),
                    r"\ro{" + tex_escape(r["heldout_reliable"]) + "}",
                    r"\ro{" + tex_escape(r["heldout_unreliable"]) + "}",
                ]
            )
            for _, r in f.iterrows()
        )

    def style_sensitivity(self, features=("ttr200", "exclam_per_1k", "question_per_1k", "second_person_per_1k")) -> str:
        t = self.store.read("style", "outlet_tests")
        specs = list(dict.fromkeys(t["specification"]))
        pcol = "p_student_holm" if "p_student_holm" in t.columns else "p_holm"
        loo = self.store.read("style", "leave_one_out") if self.store.has("style", "leave_one_out") else None
        main = t[t["specification"] == ("main sample" if "main sample" in set(t["specification"]) else "all outlets")]
        main = main.set_index("feature")
        lines = []
        for f in features:
            cells = [STYLE_ROWS[f][0].split(" (")[0].split(" per ")[0]]
            for sp in specs:
                r = t[(t["specification"] == sp) & (t["feature"] == f)].iloc[0]
                cells += [f"{num(r['mean_unreliable'], 2)} / {num(r['mean_reliable'], 2)}", p_value(r[pcol])]
            worst = "--"
            if loo is not None and main.loc[f, pcol] < 0.05 and pcol in loo.columns:
                worst = p_value(loo.loc[loo["feature"] == f, pcol].max())
            lines.append(row(cells + [worst]))
        return "\n".join(lines)

    SPECIFICATIONS = ("main", "strict", "identity_split", "main_fractional")

    def topic_specifications(self, specs: tuple[str, ...] = SPECIFICATIONS) -> str:
        frames = {
            sp: self.store.read("topics", f"{sp}_tests").set_index("unit")
            for sp in specs
            if self.store.has("topics", f"{sp}_tests")
        }
        units = list(dict.fromkeys(u for t in frames.values() for u in t.index))
        lines = []
        for unit in units:
            cells = [self.tax.short(unit)]
            for sp in specs:
                t = frames.get(sp)
                if t is None or unit not in t.index:
                    cells += ["--", "--"]
                    continue
                cells += [pct(t.loc[unit, "mean_diff"]), p_value(t.loc[unit, "p_mean_student_holm"])]
            lines.append(row(cells))
        return "\n".join(lines)

    def strata(self) -> str:
        if not self.store.has("strata", "comparisons"):
            return "% the stratum analysis has not run (set [strata] data, then run --only strata)"
        t = self.store.read("strata", "comparisons")
        lines = []
        for comp in dict.fromkeys(t["comparison"]):
            x = t[t["comparison"] == comp]
            first = x.iloc[0]
            heading = f"{first['group_a']} vs. {first['group_b']}"
            lines.append(r"\multicolumn{6}{@{}l}{\emph{" + tex_escape(heading[:1].upper() + heading[1:]) + r"}} \\")
            for unit in dict.fromkeys(x["unit"]):
                a = x[(x["unit"] == unit) & (x["measure"] == "article share")]
                n = x[(x["unit"] == unit) & (x["measure"] == "negative share")]
                cells = [self.tax.short(unit)]
                outlets = f"{integer(a['outlets_a'].iloc[0])} / {integer(a['outlets_b'].iloc[0])}" if len(a) else "--"
                cells.append(outlets)
                for y in (a, n):
                    cells += [pct(y["effect"].iloc[0]), p_value(y["p_holm"].iloc[0])] if len(y) else ["--", "--"]
                lines.append(row(cells))
        return "\n".join(lines)

    def strata_transfer(self) -> str:
        if not self.store.has("strata", "transfer"):
            return "% the stratum analysis has not run (set [strata] data, then run --only strata)"
        t = self.store.read("strata", "transfer")
        order = {"mass": 0, "late": 1}
        t = t.assign(_o=t["stratum"].map(order).fillna(2))
        t = t.sort_values(["_o", "called_unreliable"], ascending=[True, False])
        names = {"mass": "Mass audience", "late": "Collected later"}
        return "\n".join(
            row(
                [
                    names.get(r["stratum"], tex_escape(str(r["stratum"]))),
                    rf"\ro{{{r['outlet']}}}",
                    integer(r["articles"]),
                    pct(r["called_unreliable"]),
                ]
            )
            for _, r in t.iterrows()
        )

    def all(self) -> dict[str, str]:
        out = {}
        for name in (
            "corpus",
            "baseline",
            "classification_extra",
            "style",
            "topics",
            "tone",
            "models",
            "outlets",
            "words",
            "neighbours",
            "folds",
            "style_sensitivity",
            "topic_specifications",
            "calibration",
            "calibration_designs",
            "variance_partition",
            "variance_partition_balanced",
            "unsupervised",
            "themes_significant",
            "clustering",
            "betabinomial",
            "month_adjusted",
            "fixed_outlets",
            "thresholds",
            "tipping",
            "selection_topics",
            "calibration_tails",
            "simstudy_tails",
            "simstudy_bootstrap",
            "jackknife",
            "leave_two_out",
            "group_definitions",
            "selection",
            "primary",
            "agreement",
            "listed_sites",
            "strata",
            "strata_transfer",
            "simstudy_size",
            "simstudy_estimands",
            "simstudy_power",
            "simstudy_calibrated",
        ):
            try:
                out[name] = getattr(self, name)()
            except (FileNotFoundError, KeyError) as exc:
                out[name] = f"% not available: {exc}"
        return out

    def write(self, folder: Path) -> list[Path]:
        folder.mkdir(parents=True, exist_ok=True)
        written = []
        for name, text in self.all().items():
            p = folder / f"tab_{name}.tex"
            p.write_text(
                f"% generated by rona-outlets tables; do not edit\n{text}\n", encoding="utf-8"
            )
            written.append(p)
        return written
