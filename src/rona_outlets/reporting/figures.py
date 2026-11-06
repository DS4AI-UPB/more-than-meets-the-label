"""The manuscript's figures, drawn from the result files only (``rona-outlets figures``)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter
from scipy.cluster.hierarchy import dendrogram

from rona_outlets.config import Settings
from rona_outlets.outlets import RELIABLE, UNRELIABLE
from rona_outlets.reporting.style import (
    BAND,
    BLUE,
    ESTIMAND_COLOR,
    FAINT,
    GREEN,
    GRID,
    GROUP_COLOR,
    GROUP_DARK,
    GROUP_MARKER,
    INK,
    MUTED,
    NO_EFFECT_EDGE,
    NO_EFFECT_FILL,
    ORANGE,
    PINK,
    PURPLE,
    SEQUENTIAL,
    TEAL,
    apply_style,
    category_colors,
    diverging,
    group_handles,
    text_on,
)
from rona_outlets.results import ResultStore
from rona_outlets.taxonomy import Taxonomy

REL, UNR = GROUP_COLOR[RELIABLE], GROUP_COLOR[UNRELIABLE]
REL_D, UNR_D = GROUP_DARK[RELIABLE], GROUP_DARK[UNRELIABLE]
SOURCE_STYLE = [(BLUE, "o"), (PINK, "s"), (GREEN, "D"), (PURPLE, "^")]
__all__ = ["FAINT", "GRID", "INK", "MUTED", "REL", "REL_D", "UNR", "UNR_D", "Figures", "apply_style"]


class Figures:
    def __init__(
        self, store: ResultStore, settings: Settings, taxonomy: Taxonomy, out: Path, supplement: Path | None = None
    ):
        self.store, self.s, self.tax, self.out = store, settings, taxonomy, Path(out)
        self.supp = Path(supplement) if supplement else self.out
        for d in (self.out, self.supp):
            d.mkdir(parents=True, exist_ok=True)
        apply_style()

    def save(self, fig, name: str, supplement: bool = False) -> list[Path]:
        paths = []
        for ext in ("pdf", "png"):
            p = (self.supp if supplement else self.out) / f"{name}.{ext}"
            fig.savefig(p, dpi=300)
            paths.append(p)
        plt.close(fig)
        return paths

    def outlet_accuracy(self):
        ho = self.store.read("classification", "heldout_per_outlet")
        ho = ho[ho["variant"] == "plain"]
        if self.store.has("classification", "loo_per_outlet"):
            loo = self.store.read("classification", "loo_per_outlet")[["outlet", "accuracy"]].rename(
                columns={"accuracy": "loo"}
            )
            ho = ho.merge(loo, on="outlet", how="left")
        else:
            ho["loo"] = np.nan
        ho = pd.concat([ho[ho["group"] == g].sort_values("accuracy", ascending=False) for g in (RELIABLE, UNRELIABLE)])
        fig, ax = plt.subplots(figsize=(6.3, 0.19 * len(ho) + 0.4))
        y = np.arange(len(ho))[::-1]
        ax.barh(
            y, 100 * ho["accuracy"], color=[REL if g == RELIABLE else UNR for g in ho["group"]], height=0.72, zorder=2
        )
        ax.scatter(100 * ho["loo"], y, marker="D", s=14, color=INK, zorder=3)
        ax.axvline(50, color=MUTED, lw=0.8, ls="--", zorder=1)
        ax.set_yticks(y, [f"{o} (n = {int(n):,})" for o, n in zip(ho["outlet"], ho["articles"])], fontsize=7)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Articles of the held-out outlet classified correctly (%)")
        ax.grid(axis="y", visible=False)
        ax.legend(
            handles=[
                Patch(color=REL, label="established newsroom (five-fold, outlets held out)"),
                Patch(color=UNR, label="listed outlet (five-fold, outlets held out)"),
                Line2D([], [], marker="D", color=INK, lw=0, ms=4, label="leave-one-outlet-out"),
            ],
            loc="upper center",
            bbox_to_anchor=(0.45, -0.07),
            ncol=2,
            fontsize=7.5,
        )
        return self.save(fig, "fig1_outlet_accuracy")

    def _outlet_means(self, analysis, spec, units, k, n, min_n):
        c = self.store.read(analysis, f"{spec}_outlet_counts")
        ma, mb = [], []
        for u in units:
            x = c[(c["unit"] == u) & (c[n] >= min_n)]
            sh = x[k] / x[n]
            ma.append(sh[x["group"] == RELIABLE].mean())
            mb.append(sh[x["group"] == UNRELIABLE].mean())
        return np.asarray(ma, float), np.asarray(mb, float)

    def topics(self, spec: str = "main"):
        t = self.store.read("topics", f"{spec}_tests")
        yy = np.arange(len(t))[::-1]
        ma, mb = self._outlet_means(
            "topics", spec, t["unit"], "in_unit", "articles", self.s.spec(spec).min_outlet_articles
        )
        fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.4), sharey=True)
        panels = (
            (
                axes[0],
                100 * t[f"share_{RELIABLE}"],
                100 * t[f"share_{UNRELIABLE}"],
                "A. Share of articles (article as unit)",
            ),
            (axes[1], 100 * ma, 100 * mb, "B. Mean outlet share (the typical outlet)"),
        )
        values = np.concatenate([np.asarray(v, float) for p in panels for v in (p[1], p[2])])
        hi = float(np.nanmax(values)) * 1.1 + 1 if np.isfinite(values).any() else 25.0
        for ax, rv, uv, title in panels:
            for yi, r, u in zip(yy, rv, uv):
                ax.plot([r, u], [yi + 0.12, yi - 0.12], color=FAINT, lw=2, zorder=1)
            ax.scatter(rv, yy + 0.12, color=REL, edgecolor=REL_D, s=38, zorder=3, label="established")
            ax.scatter(uv, yy - 0.12, color=UNR, edgecolor=UNR_D, s=38, marker="s", zorder=3, label="listed")
            ax.set_xlim(0, hi)
            ax.set_xlabel("%")
            ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        axes[0].set_yticks(yy, [self.tax.short(u) for u in t["unit"]])
        for yi, p in zip(yy, t["p_mean_student_holm"] if "p_mean_student_holm" in t else t["p_holm"]):
            if p < 0.05:
                axes[1].text(hi * 0.98, yi, "*", ha="right", va="center", fontsize=11, color=INK)
        axes[0].legend(loc="upper center", bbox_to_anchor=(1.0, -0.17), ncol=2)
        return self.save(fig, "fig2_topics_article_vs_outlet")

    def negativity(self, spec: str = "strict"):
        """The seven substantive macro-categories (the strict specification), as in the tone table."""
        mt = self.store.read("tone", f"{spec}_mentions")
        units = list(dict.fromkeys(mt["unit"]))
        yy = np.arange(len(units))[::-1]
        fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.5), gridspec_kw={"width_ratios": [1, 1.15]})
        ax = axes[0]
        for i, unit in enumerate(units):
            for g, col, ec, mk, off in ((RELIABLE, REL, REL_D, "o", 0.16), (UNRELIABLE, UNR, UNR_D, "s", -0.16)):
                r = mt[(mt["unit"] == unit) & (mt["group"] == g)]
                if not len(r):
                    continue
                r = r.iloc[0]
                ax.scatter(
                    [100 * r["negative_share"]], [yy[i] + off], color=col, edgecolor=ec, marker=mk, s=26, zorder=3
                )
        ax.set_yticks(yy, [self.tax.short(u) for u in units])
        ax.set_xlabel("Negative mentions (%)")
        ax.set_title(
            f"A. Mention as unit ({self.s.model_name(self.s.models.primary)})", fontsize=8.5, loc="left", color=INK
        )
        ax.legend(
            handles=[
                Line2D([], [], marker="o", color=REL, markeredgecolor=REL_D, lw=0, label="established"),
                Line2D([], [], marker="s", color=UNR, markeredgecolor=UNR_D, lw=0, label="listed"),
            ],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.2),
            ncol=2,
        )
        ax = axes[1]
        t = self.store.read("tone", f"{spec}_tests").set_index("unit")
        for i, unit in enumerate(units):
            if unit not in t.index:
                continue
            r = t.loc[unit]
            for est, lo_c, hi_c, col, mk, off, label in (
                (
                    "mean_diff",
                    "mean_ci_low",
                    "mean_ci_high",
                    ESTIMAND_COLOR["typical"],
                    "o",
                    0.14,
                    "typical outlet (primary)",
                ),
                ("pooled_diff", None, None, ESTIMAND_COLOR["pooled"], "D", -0.14, "pooled content"),
            ):
                if pd.isna(r.get(est)):
                    continue
                yi = yy[i] + off
                if lo_c is not None:
                    ax.plot([100 * r[lo_c], 100 * r[hi_c]], [yi, yi], color=col, lw=1.1)
                ax.scatter([100 * r[est]], [yi], marker=mk, s=22, color=col, zorder=3, label=label if i == 0 else None)
        ax.axvline(0, color=MUTED, lw=0.8)
        sesoi = 100 * self.s.power.sesoi
        ax.axvspan(-sesoi, sesoi, color=BAND, alpha=0.6, zorder=0, lw=0)
        ax.set_yticks(yy, [])
        ax.set_ylim(axes[0].get_ylim())
        ax.set_xlabel("Listed minus established outlets (percentage points)")
        ax.set_title("B. Outlet as unit: two estimands", fontsize=8.5, loc="left", color=INK)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7.5)
        fig.subplots_adjust(wspace=0.22)
        return self.save(fig, "fig3_negativity_mentions_vs_outlets")

    def _power_frame(self) -> tuple[pd.DataFrame, str]:
        """Per unit: MDE and interval of each measure."""
        if self.store.has("calibration", "tests") and self.store.has("topics", "main_tests"):
            cal = self.store.read("calibration", "tests")
            top = self.store.read("topics", "main_tests").set_index("unit")
            tone_spec = "main" if self.store.has("tone", "main_tests") else self.s.tone.specifications[0]
            ton = self.store.read("tone", f"{tone_spec}_tests").set_index("unit")
            rows = []
            for unit in top.index:
                row = {"unit": unit}
                for pre, measure, t in (("share", "article share", top), ("neg", "negative share", ton)):
                    c = cal[(cal["unit"] == unit) & (cal["measure"] == measure)]
                    row[f"{pre}_mde"] = c["mde_typical"].iloc[0] if len(c) and "mde_typical" in c else np.nan
                    lo = t.loc[unit, "mean_ci_low"] if unit in t.index else np.nan
                    hi = t.loc[unit, "mean_ci_high"] if unit in t.index else np.nan
                    row[f"{pre}_ci_low"], row[f"{pre}_ci_high"] = lo, hi
                    row[f"{pre}_equivalent"] = str(bool(-self.s.power.sesoi < lo and hi < self.s.power.sesoi))
                rows.append(row)
            return pd.DataFrame(rows), "95% interval of the typical-outlet difference"
        level = int(round(100 * self.s.power.ci_level))
        return self.store.read("nulls", "power_equivalence"), f"{level}% outlet-bootstrap interval of the difference"

    def power(self):
        pe, interval_label = self._power_frame()
        yy = np.arange(len(pe))[::-1]
        fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.3), sharey=True)
        cap = 100 * self.s.power.max_effect
        col = ESTIMAND_COLOR["typical" if "typical-outlet" in interval_label else "pooled"]
        for ax, pre, title in (
            (axes[0], "share", "A. Share of articles"),
            (axes[1], "neg", "B. Share of negative mentions"),
        ):
            for yi, (_, r) in zip(yy, pe.iterrows()):
                if pd.isna(r.get(f"{pre}_mde")):
                    continue
                mde = 100 * float(r[f"{pre}_mde"])
                ax.barh(
                    yi,
                    cap if np.isinf(mde) else mde,
                    color=NO_EFFECT_FILL,
                    edgecolor=NO_EFFECT_EDGE,
                    height=0.62,
                    zorder=2,
                    hatch="//" if np.isinf(mde) else None,
                )
                lo, hi = 100 * r[f"{pre}_ci_low"], 100 * r[f"{pre}_ci_high"]
                ax.plot([lo, hi], [yi, yi], color=col, lw=1.6, zorder=3)
                for x in (lo, hi):
                    ax.plot([x, x], [yi - 0.18, yi + 0.18], color=col, lw=1.2, zorder=3)
                if str(r[f"{pre}_equivalent"]) == "True":
                    ax.text(hi + 1, yi, "equivalent", va="center", fontsize=6.5, color=INK)
            sesoi = 100 * self.s.power.sesoi
            ax.axvspan(-sesoi, sesoi, color=BAND, alpha=0.8, zorder=0, lw=0)
            ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
            lows = 100 * pe[f"{pre}_ci_low"].dropna() if f"{pre}_ci_low" in pe else pd.Series([0.0])
            highs = 100 * pe[f"{pre}_ci_high"].dropna() if f"{pre}_ci_high" in pe else pd.Series([0.0])
            ax.set_xlim(min(-15.0, float(lows.min()) - 2), max(cap + 2, float(highs.max()) + 2))
            ax.set_xlabel("Percentage points (listed minus established)")
            ax.set_title(title, fontsize=8.5, loc="left", color=INK)
        axes[0].set_yticks(yy, [self.tax.short(u) for u in pe["unit"]])
        handles = [
            Patch(
                facecolor=NO_EFFECT_FILL,
                edgecolor=NO_EFFECT_EDGE,
                label=f"minimum detectable effect, either direction ({int(100 * self.s.power.power)}% power, "
                "$\\alpha$ = 0.05)",
            ),
            Line2D([], [], color=col, lw=1.6, label=interval_label),
            Patch(color=BAND, label=f"equivalence margin (±{sesoi:.0f} pp)"),
        ]
        mdes = pd.concat([pe[c] for c in ("share_mde", "neg_mde") if c in pe]).astype(float)
        if np.isinf(mdes).any():
            handles.append(
                Patch(
                    facecolor=NO_EFFECT_FILL,
                    edgecolor=NO_EFFECT_EDGE,
                    hatch="//",
                    label=f"not detectable up to {cap:.0f} pp",
                )
            )
        axes[0].legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(1.0, -0.17),
            ncol=2,
            fontsize=7.5,
        )
        fig.subplots_adjust(wspace=0.06)
        return self.save(fig, "fig4_power_equivalence")

    CALIBRATION_TESTS = (
        ("permutation_pooled", "Permutation of the pooled difference"),
        ("permutation_mean", "Permutation of the typical-outlet difference"),
        ("mann_whitney", "Mann-Whitney test of outlet shares"),
        ("cr2_pooled", "CR2, pooled difference"),
        ("wild_pooled", "Wild cluster bootstrap-t, pooled difference"),
        ("studentized_pooled", "Studentized permutation, pooled difference"),
        ("cr2_mean", "CR2 (= Welch), typical-outlet difference"),
        ("betabinomial", "Beta-binomial, a dispersion per group (LR test)"),
        ("studentized_mean", "Studentized permutation, typical-outlet difference"),
    )

    def calibration(self):
        cal = self.store.read("calibration", "tests")
        tests = [(c, lab) for c, lab in self.CALIBRATION_TESTS if f"size_{c}" in cal.columns]
        measures = list(dict.fromkeys(cal["measure"]))
        colors = category_colors(measures, palette=(TEAL, ORANGE))
        markers = dict(zip(measures, ("s", "o")))
        fig, ax = plt.subplots(figsize=(6.8, 3.2))
        alpha = self.s.calibration.alpha
        ax.axvspan(alpha / 2, 1.5 * alpha, color=BAND, alpha=0.8, lw=0, zorder=0)
        ax.axvline(alpha, color=MUTED, lw=0.8, ls="--", zorder=1)
        yy = np.arange(len(tests))[::-1]
        rng = np.random.default_rng(0)
        for yi, (col, _) in zip(yy, tests):
            for m in measures:
                v = cal.loc[cal["measure"] == m, f"size_{col}"].to_numpy(float)
                ax.scatter(
                    v,
                    yi + rng.uniform(-0.18, 0.18, len(v)),
                    s=16,
                    marker=markers[m],
                    color=colors[m],
                    edgecolor="white",
                    linewidth=0.4,
                    zorder=3,
                )
            med = float(np.nanmedian(cal[f"size_{col}"]))
            ax.plot([med, med], [yi - 0.3, yi + 0.3], color=INK, lw=1.6, zorder=4)
            ax.text(
                1.01,
                yi,
                f"{med:.3f}",
                va="center",
                ha="left",
                fontsize=7,
                color=INK,
                transform=ax.get_yaxis_transform(),
            )
        ax.set_xscale("log")
        ax.set_xlim(0.015, 0.8)
        ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5], ["0.02", "0.05", "0.10", "0.20", "0.50"])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.text(1.01, 1.0, "median", va="bottom", ha="left", fontsize=7, color=MUTED, transform=ax.transAxes)
        ax.set_yticks(yy, [lab for _, lab in tests])
        labels = ax.get_yticklabels()
        labels[-1].set_fontweight("bold")
        ax.set_xlabel("Rejection rate under the null at $\\alpha$ = 0.05 (log scale)")
        handles = [Line2D([], [], marker=markers[m], color=colors[m], ls="", markersize=5, label=m) for m in measures]
        handles += [
            Line2D([], [], color=INK, lw=1.6, label="median over measures"),
            Patch(color=BAND, label=f"{alpha / 2:.3f} to {1.5 * alpha:.3f}"),
        ]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.35, -0.2), ncol=4, fontsize=7)
        ax.grid(axis="y", visible=False)
        return self.save(fig, "fig_calibration")

    SIM_LABELS = (
        ("permutation_pooled", "Permutation, pooled"),
        ("studentized_pooled", "Studentized permutation, pooled"),
        ("cr2_pooled", "CR2, pooled"),
        ("wild_pooled", "Wild cluster bootstrap-t, pooled"),
        ("mann_whitney", "Mann-Whitney, outlet shares"),
        ("glmm", "Mixed model, common variance"),
        ("betabinomial", "Beta-binomial, variance per group"),
        ("permutation_mean", "Permutation, typical outlet"),
        ("cr2_mean", "CR2 (= Welch), typical outlet"),
        ("studentized_mean", "Studentized permutation, typical outlet"),
    )

    def simstudy(self):
        from matplotlib.colors import LogNorm
        from outletwise.simstudy import own_null_sizes

        o = own_null_sizes(self.store.read("simstudy", "grid"))
        designs = sorted({(int(a), int(b)) for a, b in zip(o["m_a"], o["m_b"])}, key=lambda d: (d[0] + d[1], d[0]))
        ratios = sorted(o["ratio"].unique())
        tests = [(t, lab) for t, lab in self.SIM_LABELS if t in set(o["test"])]
        fig, axes = plt.subplots(2, 1, figsize=(6.8, 6.4), sharex=True)
        norm = LogNorm(vmin=0.02, vmax=0.4)
        cmap = plt.get_cmap(SEQUENTIAL)
        alpha = self.s.simstudy.alpha
        for ax, (vsd, title) in zip(axes, ((0.0, "A. Equal volumes"), (1.0, "B. Unequal volumes"))):
            sel = o[(o["volume_sd"] > 0) == (vsd > 0)]
            w = sel.groupby(["test", "m_a", "m_b", "ratio"])["size_own"].max()
            mat = np.full((len(tests), len(designs) * len(ratios)), np.nan)
            for i, (t, _) in enumerate(tests):
                for j, (d, r) in enumerate((d, r) for d in designs for r in ratios):
                    mat[i, j] = w.get((t, d[0], d[1], r), np.nan)
            ax.imshow(np.clip(mat, 0.02, 0.4), cmap=cmap, norm=norm, aspect="auto")
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    v = mat[i, j]
                    if np.isnan(v):
                        ax.text(j, i, "\u2013", ha="center", va="center", fontsize=6.5, color=MUTED)
                        continue
                    ink = text_on(SEQUENTIAL, norm, float(np.clip(v, 0.02, 0.4)))
                    ax.text(
                        j,
                        i,
                        f"{v:.2f}",
                        ha="center",
                        va="center",
                        fontsize=6.3,
                        color=ink,
                        fontweight="bold" if v > 1.5 * alpha else "normal",
                    )
            for k in range(1, len(designs)):
                ax.axvline(k * len(ratios) - 0.5, color="white", lw=2)
            ax.set_yticks(range(len(tests)), [lab for _, lab in tests], fontsize=7)
            ax.get_yticklabels()[-1].set_fontweight("bold")
            ax.set_title(title, fontsize=8.5, loc="left", color=INK, pad=16 if vsd == 0 else 6)
            ax.grid(False)
        axes[-1].set_xticks(range(len(designs) * len(ratios)), [f"{r:g}" for _ in designs for r in ratios], fontsize=7)
        axes[-1].set_xlabel("Variance ratio, listed / established, within designs of established / listed outlets")
        for k, d in enumerate(designs):
            axes[0].text(
                (k + 0.5) * len(ratios) - 0.5,
                -0.65,
                f"{d[0]} / {d[1]}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=INK,
            )
        fig.subplots_adjust(hspace=0.18, left=0.33, right=0.98, top=0.93, bottom=0.09)
        return self.save(fig, "fig_simstudy")

    def similarity(self):
        dist = self.store.read("vocabulary", "js_distance").set_index("outlet")
        link = self.store.read("vocabulary", "linkage").to_numpy(float)
        groups = self.store.read("vocabulary", "neighbours").drop_duplicates("outlet").set_index("outlet")["group"]
        outlets = list(dist.index)
        n = len(outlets)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, max(4, 0.24 * n)), gridspec_kw={"width_ratios": [1, 2]})
        d = dendrogram(
            link,
            labels=outlets,
            orientation="left",
            ax=ax1,
            leaf_font_size=6.5,
            color_threshold=0,
            above_threshold_color=MUTED,
        )
        for t in ax1.get_yticklabels():
            t.set_color(REL_D if groups.get(t.get_text()) == RELIABLE else UNR_D)
        order = [outlets.index(o) for o in d["ivl"]]
        im = ax2.imshow(dist.to_numpy()[np.ix_(order, order)], cmap=SEQUENTIAL, aspect="auto")
        names = [outlets[i] for i in order]
        ax2.set_xticks(range(n), names, rotation=90, fontsize=5.5)
        ax2.set_yticks(range(n), [])
        ax2.tick_params(axis="y", length=0)
        fig.subplots_adjust(wspace=0.4)
        ax2.invert_yaxis()
        ax2.grid(False)
        fig.colorbar(im, ax=ax2, fraction=0.04, label="Jensen-Shannon distance")
        ax1.set_title("Average-linkage clustering", fontsize=8.5, loc="left")
        ax2.set_title("Distance between the outlets' word distributions", fontsize=8.5, loc="left")
        return self.save(fig, "site_similarity", supplement=True)

    def agendas(self, spec: str = "main"):
        sh = self.store.read("topics", f"{spec}_outlet_shares")
        wide = sh.pivot(index="outlet", columns="unit", values="share")
        units = list(dict.fromkeys(sh["unit"]))
        wide = wide[units]
        grp = sh.drop_duplicates("outlet").set_index("outlet")["group"]
        order = []
        for g in (RELIABLE, UNRELIABLE):
            order += list(wide.loc[grp[grp == g].index].sort_values(units[0], ascending=False).index)
        wide = wide.loc[order]
        fig, ax = plt.subplots(figsize=(1.0 * len(units) + 3, 0.22 * len(wide) + 1.8))
        im = ax.imshow(wide.to_numpy(float), cmap=SEQUENTIAL, aspect="auto", vmin=0)
        ax.set_yticks(range(len(wide)), wide.index, fontsize=6.5)
        for tick, o in zip(ax.get_yticklabels(), wide.index):
            tick.set_color(REL_D if grp[o] == RELIABLE else UNR_D)
        ax.set_xticks(range(len(units)), [self.tax.short(u) for u in units], rotation=35, ha="right", fontsize=7)
        ax.grid(False)
        for i in range(len(wide)):
            for j in range(len(units)):
                v = wide.iloc[i, j]
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=5.5, color=text_on(im.cmap, im.norm, v))
        fig.colorbar(im, ax=ax, fraction=0.03, label="share of the outlet's articles")
        return self.save(fig, "site_macro", supplement=True)

    def macro_validation(self):
        views = [
            (n, f)
            for n, f in (("Co-occurrence in passages (NPMI)", "similarity_npmi"),)
            if self.store.has("macro_validation", f)
        ]
        if not views:
            return []
        fig, axes = plt.subplots(1, len(views), figsize=(5.2 * len(views), 5))
        axes = np.atleast_1d(axes)
        for ax, (title, f) in zip(axes, views):
            m = self.store.read("macro_validation", f).set_index("category")
            cats = sorted(
                m.index, key=lambda c: (self.tax.macro_ids.index(self.tax.cat2macro[c]), self.tax.category_ids.index(c))
            )
            mm = m.loc[cats, cats].to_numpy(float).copy()
            np.fill_diagonal(mm, np.nan)
            vmax = np.nanmax(np.abs(mm))
            im = ax.imshow(mm, cmap=diverging(), vmin=-vmax, vmax=vmax)
            ax.set_xticks(range(len(cats)), cats, rotation=70, ha="right", fontsize=6)
            ax.set_yticks(range(len(cats)), cats, fontsize=6)
            ax.grid(False)
            start = 0
            for mid in self.tax.macro_ids:
                k = sum(1 for c in cats if self.tax.cat2macro[c] == mid)
                if k:
                    ax.add_patch(plt.Rectangle((start - 0.5, start - 0.5), k, k, fill=False, lw=2, ec=INK, zorder=5))
                    start += k
            fig.colorbar(im, ax=ax, fraction=0.04, label="NPMI" if "npmi" in f else "cosine similarity")
            ax.set_title(title, fontsize=8.5, loc="left")
        return self.save(fig, "macro_validation", supplement=True)

    def themes(self):
        """For every theme system: the outlet shares of each tested theme (dots), by group, with group medians."""
        ov = self.store.read("themes", "overview")
        systems = [r["system"] for _, r in ov.iterrows() if r.get("status") == "ok" and r.get("selected", 0) > 0]
        if not systems:
            raise FileNotFoundError("no theme system with a tested theme")
        paths = []
        for system in systems:
            t = self.store.read("themes", f"{system}_tests")
            sh = self.store.read("themes", f"{system}_outlet_shares")
            units = [str(u) for u in t["unit"]]
            sh.columns = [str(c) for c in sh.columns]
            many = len(units) > 25
            fig, ax = plt.subplots(figsize=(6.4, (0.24 if many else 0.32) * len(units) + 1.2))
            rng = np.random.default_rng(0)
            for i, u in enumerate(units):
                y = len(units) - 1 - i
                for g, dy in ((RELIABLE, 0.15), (UNRELIABLE, -0.15)):
                    v = 100 * sh.loc[sh["group"] == g, u].to_numpy(float) if u in sh else np.array([])
                    ax.scatter(
                        v,
                        y + dy + rng.uniform(-0.05, 0.05, len(v)),
                        s=9,
                        color=GROUP_COLOR[g],
                        marker=GROUP_MARKER[g],
                        alpha=0.75,
                        lw=0,
                        zorder=2,
                    )
                    if len(v):
                        ax.plot([np.median(v)] * 2, [y + dy - 0.12, y + dy + 0.12], color=INK, lw=1.6, zorder=3)
            ax.set_yticks(np.arange(len(units))[::-1], [str(x)[:48] for x in t["label"]], fontsize=5.5 if many else 6.5)
            ax.set_ylim(-0.6, len(units) - 0.4)
            ax.grid(axis="y", color=GRID, lw=0.4, zorder=0)
            ax.set_xscale("function", functions=(lambda x: np.sqrt(np.clip(x, 0, None)), np.square))
            shown = [u for u in units if u in sh]
            hi = 100 * float(np.nanmax(sh[shown].to_numpy(float))) if shown else 1.0
            ticks = [t for t in (0, 1, 5, 10, 20, 40, 60, 100) if t <= hi * 1.05]
            ax.set_xticks(ticks, [str(t) for t in ticks])
            ax.set_xlim(0, hi * 1.05)
            ax.set_xlabel("Share of the outlet's articles (%, square-root scale)")
            ms = self.s.themes.min_share
            scope = f"all {len(units)} themes"
            if ms > 0:
                scope = f"the {len(units)} themes with at least {ms:.0%} of the corpus"
            ax.set_title(f"{system}: {scope}", fontsize=8.5, loc="left", color=INK)
            ax.legend(handles=group_handles(), loc="lower right", fontsize=7)
            paths += self.save(fig, f"themes_{system}", supplement=True)
        return paths

    def unsupervised_maps(self):
        mp = self.store.read("unsupervised", "maps")
        tests = self.store.read("unsupervised", "tests").set_index("representation")
        reps = list(dict.fromkeys(mp["representation"]))
        cols = 3
        rows = int(np.ceil(len(reps) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(6.6, 2.2 * rows))
        for ax, rep in zip(np.atleast_1d(axes).ravel(), reps):
            d = mp[mp["representation"] == rep]
            for g in (RELIABLE, UNRELIABLE):
                x = d[d["group"] == g]
                ax.scatter(
                    x["x"],
                    x["y"],
                    s=16,
                    color=GROUP_COLOR[g],
                    marker=GROUP_MARKER[g],
                    edgecolor="white",
                    lw=0.4,
                    zorder=2,
                )
            r = tests.loc[rep]
            p = r["p_permanova"]
            ptxt = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
            ax.set_title(f"{rep}\nR² = {r['r2']:.2f}, {ptxt}", fontsize=7, color=INK)
            ax.set_xticks([])
            ax.set_yticks([])
        for ax in np.atleast_1d(axes).ravel()[len(reps) :]:
            ax.axis("off")
        fig.legend(handles=group_handles(), loc="lower center", ncol=2, fontsize=7.5)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        return self.save(fig, "unsupervised_maps", supplement=True)

    def all(self) -> dict[str, list[Path] | str]:
        out = {}
        for name in (
            "outlet_accuracy",
            "topics",
            "negativity",
            "power",
            "calibration",
            "simstudy",
            "similarity",
            "agendas",
            "macro_validation",
            "themes",
            "unsupervised_maps",
        ):
            if name == "simstudy" and not self.store.has("simstudy", "grid"):
                continue
            try:
                out[name] = getattr(self, name)()
            except (FileNotFoundError, KeyError) as exc:
                out[name] = f"not drawn: {exc}"
                plt.close("all")
        return out
