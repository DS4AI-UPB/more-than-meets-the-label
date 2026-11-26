"""End to end on the synthetic project: every analysis runs, and the planted properties come out."""

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from rona_outlets.outlets import RELIABLE, UNRELIABLE
from rona_outlets.reporting.figures import Figures
from rona_outlets.reporting.numcheck import check
from rona_outlets.reporting.summary import build
from rona_outlets.reporting.tables import Tables

pytestmark = pytest.mark.slow


def test_every_analysis_runs(ran):
    ctx, results = ran
    for name, r in results.items():
        assert r["status"] in ("ok", "skipped"), (name, r)
    assert results["validation"]["status"] == "skipped"  # no hand labels in the synthetic project
    manifest = json.loads((ctx.store.root / "manifest.json").read_text())
    assert manifest["settings"]["seed"] == 13 and "classification" in manifest["analyses"]


def test_classification_learns_outlets_more_than_groups(ran):
    ctx, _ = ran
    t = ctx.store.read("classification", "summary")
    plain = t[t["variant"] == "plain"].set_index("evaluation")["macro_f1_mean"]
    assert plain["random"] > plain["outlets_held_out"] + 0.05
    per = ctx.store.read("classification", "heldout_per_outlet")
    unrel = [o for o in ctx.registry.select(["@group=unreliable"]) if o not in ctx.excluded]
    mainstream = unrel[3]  # the unreliable outlet that writes like a newsroom
    acc = per[per["variant"] == "plain"].set_index("outlet")["accuracy"]
    assert acc[mainstream] < acc[[o for o in unrel if o != mainstream]].median()
    oi = ctx.store.read_json("classification", "outlet_identification_plain")
    assert oi["accuracy"] > 5 * oi["majority"]
    rs = ctx.store.read("classification", "released_split")
    assert {"recall_reliable", "recall_unreliable", "balanced_accuracy"} <= set(rs.columns)


def test_style_group_effects_hold_and_single_outlet_effects_do_not(ran):
    ctx, _ = ran
    t = ctx.store.read("style", "outlet_tests")
    main = t[t["specification"] == "main sample"].set_index("feature")
    assert main.loc["exclam_per_1k", "p_holm"] < 0.05 and main.loc["exclam_per_1k", "r"] > 0
    assert main.loc["exclam_per_1k", "p_student_holm"] < 0.05 and main.loc["exclam_per_1k", "mean_diff"] > 0
    assert main.loc["second_person_per_1k", "p_holm"] < 0.05
    assert main.loc["first_person_per_1k", "p_holm"] > 0.05  # one storyteller is not a group effect
    eff = ctx.store.read("style", "article_effects").set_index("feature")
    assert eff.loc["first_person_per_1k", "cliffs_delta"] > 0  # ... although visible over articles
    loo = ctx.store.read("style", "leave_one_out")
    assert loo["left_out"].nunique() == len(ctx.registry.outlets) - len(ctx.excluded)
    assert set(t["specification"]) == {"main sample", *ctx.settings.style.sensitivity}


def test_topics_identity_is_a_group_effect_justice_a_single_outlet(ran):
    ctx, _ = ran
    t = ctx.store.read("topics", "main_tests").set_index("unit")
    assert t.loc["IDENTITY_VALUES", "p_holm"] < 0.05 and t.loc["IDENTITY_VALUES", "r"] > 0
    assert t.loc["JUSTICE_ORDER", f"residual_{UNRELIABLE}"] > 1.96  # clear over articles ...
    assert t.loc["JUSTICE_ORDER", "p_holm"] > 0.05  # ... not across outlets
    split = ctx.store.read("topics", "identity_split_tests")
    assert {"SUVERANITATE_IDENTITATE", "RELIGIE_VALORI"} <= set(split["unit"])
    chi = ctx.store.read_json("topics", "main_chi_square")
    assert chi["dof"] == len(t) - 1


def test_tone_nulls_models_and_robustness_tables(ran):
    ctx, _ = ran
    tone = ctx.store.read("tone", "strict_tests")
    assert "OTHER" not in set(tone["unit"]) and {"p_permutation_holm", "ci_low", "ci_high"} <= set(tone.columns)
    pe = ctx.store.read("nulls", "power_equivalence")
    assert {"share_mde", "share_mde_family", "neg_mde", "share_bound", "neg_equivalent"} <= set(pe.columns)
    ok = pe["share_mde"].replace(np.inf, np.nan).dropna()
    fam = pe.loc[ok.index, "share_mde_family"].replace(np.inf, 1.0)
    assert (fam >= ok).all()  # the stricter level needs larger effects
    cons = ctx.store.read("models", "consistency")
    assert set(cons["measure"]) == {"article share", "negative share"} and (cons["sources"] <= 3).all()
    jk = ctx.store.read("robustness", "jackknife")
    assert (jk["max_p_holm"] >= jk["min_p_holm"]).all()
    gd = ctx.store.read("robustness", "group_definitions")
    assert gd["definition"].nunique() == len(ctx.settings.robustness.group_definitions)
    cl = ctx.store.read("robustness", "clustering")
    assert (cl["design_effect"].dropna() > 0).all() and cl["p_wild"].dropna().between(0, 1).all()


def test_composition_and_agreement(ran):
    ctx, _ = ran
    g = ctx.store.read("composition", "groups")
    assert set(g["data"]) == {"corpus"} and (g["effective_outlets"] <= g["outlets"]).all()
    pairs = ctx.store.read("agreement", "pairs")
    assert set(pairs["passages_of"]) == {"all", RELIABLE, UNRELIABLE}
    assert pairs["labeled_f1"].between(0, 1).all() and (pairs["labeled_f1"] <= pairs["unlabeled_f1"]).all()


def test_tables_figures_report_and_numcheck(ran, tmp_path):
    ctx, _ = ran
    written = Tables(ctx.store, ctx.settings, ctx.taxonomy).write(tmp_path / "tables")
    text = {p.stem: p.read_text() for p in written}
    assert all("not available" not in t for t in text.values()), [k for k, t in text.items() if "not available" in t]
    assert text["tab_baseline"].count(r"\\") >= 7 and "Leave-one-outlet-out" in text["tab_baseline"]
    assert text["tab_topics"].count(r"\\") == 8
    figs = Figures(ctx.store, ctx.settings, ctx.taxonomy, tmp_path / "figures").all()
    assert all(not isinstance(v, str) for v in figs.values()), figs
    assert (tmp_path / "figures" / "fig4_power_equivalence.pdf").stat().st_size > 1000
    md = build(ctx.store, ctx.settings, ctx.taxonomy)
    assert "RQ1" in md and "RQ3" in md
    assert "variance partition" in md  # the revision's analyses are in the report
    tex = tmp_path / "x.tex"
    tex.write_text(
        r"The probe scores "
        + text["tab_baseline"].splitlines()[1].split("&")[1].split("(")[0]
        + r" and 98765.4321 \cite{x2019}."
    )
    missing = check([tex], ctx.store.root)
    assert list(missing["number"]) == ["98765.4321"]


def test_resume_skips_unchanged_analyses(project, ran):
    from rona_outlets import pipeline

    again = pipeline.run(project[1], only=["composition", "vocabulary"], resume=True)
    assert all(r["status"] == "ok" for r in again.values())


def test_cli(project, ran):
    cfg = str(project[0])
    out = subprocess.run(
        [sys.executable, "-m", "rona_outlets", "check-data", "--config", cfg], capture_output=True, text=True
    )
    assert out.returncode == 0, out.stdout + out.stderr
    assert "ok      articles.csv" in out.stdout
    out = subprocess.run(
        [sys.executable, "-m", "rona_outlets", "run", "--config", cfg, "--only", "nope"], capture_output=True, text=True
    )
    assert out.returncode != 0


def test_validation_sample_and_scoring(ctx, tmp_path):
    from rona_outlets.analyses import validation as V

    m = ctx.data.mentions("e4b")
    sheet, key = V.draw_sample(m, ctx.data.passages(), ctx, "main", 6)  # outlet design: 6 items per outlet
    assert len(sheet) == len(key) and "group" not in sheet.columns and "outlet" not in sheet.columns
    per_outlet = key.groupby("outlet").size()
    assert per_outlet.max() <= 6 and set(per_outlet.index) == set(m["outlet"]) - set(ctx.excluded)
    assert key.groupby("outlet")["polarity_model"].nunique().min() >= 2  # spread over the polarities
    assert key["weight"].astype(float).gt(0).all() and key["double"].any()
    b = V.sheet_b(sheet, key)
    assert 0 < len(b) < len(sheet) and set(b["item_id"]) <= set(sheet["item_id"])
    perfect = key.rename(columns={"category_model": "category_human", "polarity_model": "polarity_human"})
    r = V.score(key.astype(str), perfect.astype(str), m, n_perm=199, n_boot=20)
    acc = r["accuracy"]
    assert (acc.loc[acc["group"].isin([RELIABLE, UNRELIABLE]), "accuracy"] == 1).all()
    ppi = r["negative_share_ppi"]
    assert np.allclose(ppi["ppi_share"], ppi["model_share"])  # no errors: nothing to correct
    co = r["corrected_outlets"]
    assert np.allclose(co["corrected_share"], co["model_share"])
    wrong = perfect.assign(polarity_human="negative")
    r2 = V.score(key.astype(str), wrong.astype(str), m, n_perm=199)
    assert (r2["negative_share_ppi"]["ppi_share"] > r2["negative_share_ppi"]["model_share"]).all()
    # two coders: B agrees with A on half of the double-coded items; the adjudicated label wins
    two = pd.concat([perfect.assign(coder="A"), perfect[perfect["item_id"].isin(b["item_id"])].assign(coder="B")])
    flip = two["coder"].eq("B") & (np.arange(len(two)) % 2 == 0)
    two.loc[flip, "polarity_human"] = "positive"
    ag = V.agreement(key.astype(str), two.astype(str), bootstrap=0)
    ag = ag[ag["group"] == "all"].set_index(["label", "pair"])
    assert ag.loc[("polarity", "coder A vs coder B"), "alpha"] < 1
    assert ag.loc[("polarity", "model vs human"), "alpha"] == 1  # coder A's labels are used


def test_krippendorff_alpha():
    from rona_outlets.analyses.validation import krippendorff_nominal

    assert krippendorff_nominal([["a", "a"], ["b", "b"], ["c", "c"]]) == 1
    assert krippendorff_nominal([["a", "b"], ["b", "a"]]) < 0
    # Krippendorff (2011), the example of four coders and twelve units with missing values: nominal alpha = 0.743
    data = [["1", "1", None, "1"], ["2", "2", "3", "2"], ["3", "3", "3", "3"], ["3", "3", "3", "3"],
            ["2", "2", "2", "2"], ["1", "2", "3", "4"], ["4", "4", "4", "4"], ["1", "1", "2", "1"],
            ["2", "2", "2", "2"], [None, "5", "5", "5"], [None, None, "1", "1"], [None, "3", None, None]]  # fmt: skip
    assert abs(krippendorff_nominal(data) - 0.743) < 0.001


def test_new_diagnostics(ran):
    ctx, _ = ran
    vd = ctx.store.read("style", "variance_decomposition")
    total = vd[["between_groups", "between_outlets_within_group", "within_outlets"]].sum(axis=1)
    assert np.allclose(total, 1.0)
    forms = ctx.store.read("style", "pronoun_forms")
    assert {"voi", "noi"} <= set(forms["form"]) and forms["homograph_share"].dropna().between(0, 1).all()
    assert set(ctx.store.read("style", "pronouns_without_homographs")["without"]) == {"voi", "noi"}
    assign = ctx.store.read_json("topics", "main_assignment")
    assert 0 <= assign["tied_share_reliable"] <= 1 and assign["fallback_articles"] >= 0
    assert len(ctx.store.read("vocabulary", "assortativity_matched")) == 3
    rep = ctx.store.read("classification", "heldout_repeats")
    assert set(rep["repeat"]) == {1, 2}


def test_published_outlet_counts_reproduce_the_tests(ran):
    """Every outlet-level tone test can be rerun from the per-outlet counts alone (no article text needed)."""
    from outletwise.outlet_level import OutletCounts, permutation_test

    ctx, _ = ran
    counts = ctx.store.read("tone", "strict_outlet_counts")
    tests = ctx.store.read("tone", "strict_tests").set_index("unit")
    spec = ctx.settings.spec("strict")
    for unit, g in counts.groupby("unit"):
        c = OutletCounts.from_frame(g.rename(columns={"negative": "k", "mentions": "n"}), group_b=UNRELIABLE).at_least(
            spec.min_outlet_mentions
        )
        if c.testable():
            r = permutation_test(c, ctx.settings.outlet_tests.permutations, ctx.seed)
            assert r["p"] == pytest.approx(tests.loc[unit, "p_permutation"])


def test_regex_semantics_do_not_depend_on_the_string_backend():
    """Words that begin or end with a diacritic are counted (Python re, not RE2, whatever pandas is backed by)."""
    import pandas as pd

    from rona_outlets.analyses.style import compute_features

    text = "Voi și dumneavoastră știți: noastră e casa. ȘOC ÎNTÂI aici, tu știi."
    df = pd.DataFrame({"outlet": ["a.ro"], "group": ["reliable"], "title": ["ȘOC"], "text": [text], "word_count": [12]})
    frames = [df, df.astype({"text": "string", "title": "string"})]
    try:
        import pyarrow  # noqa: F401  (with pyarrow, pandas would match with RE2, whose \b is ASCII-only)

        frames.append(df.astype({"text": "string[pyarrow]", "title": "string[pyarrow]"}))
    except ImportError:
        pass
    for frame in frames:
        f = compute_features(frame).iloc[0]
        assert f["second_person_per_1k"] == pytest.approx(1000 * 3 / 12)  # voi, dumneavoastră, tu
        assert f["first_person_per_1k"] == pytest.approx(1000 * 1 / 12)  # noastră
        assert f["caps_per_1k"] == pytest.approx(1000 * 2 / 12)  # ȘOC, ÎNTÂI


def test_outlet_counts_are_written_for_every_test(ran):
    ctx, _ = ran
    for analysis, name in (("topics", "main_outlet_counts"), ("nulls", "outlet_counts"), ("models", "outlet_counts")):
        assert len(ctx.store.read(analysis, name)) > 0, (analysis, name)
    m = ctx.store.read("models", "outlet_counts")
    assert set(m["measure"]) == {"article share", "negative share"} and m["source"].nunique() == 3


def test_demo_from_raw_runs_every_step(tmp_path):
    """Raw files -> clean -> verify -> annotate (rule-based stand-in, two shards) -> tables -> every analysis."""
    from rona_outlets.cli import main

    assert main(["demo", str(tmp_path), "--from-raw"]) == 0
    res = tmp_path / "results"
    tests = pd.read_csv(res / "selection" / "tests.csv")
    assert {"did", "typical", "p_typical"} <= set(tests.columns) and (tests["unit"] == "ALL").any()
    groups = pd.read_csv(res / "composition" / "groups.csv")
    assert {"corpus", "annotated", "with passages"} <= set(groups["data"])
    topics = pd.read_csv(res / "topics" / "main_tests.csv").set_index("unit")
    assert topics.loc["IDENTITY_VALUES", "r"] > 0.5  # planted: unreliable outlets write more about it
    assert (tmp_path / "data" / "annotations" / "rules" / "verification.md").exists()
    themes = pd.read_csv(res / "themes" / "overview.csv").set_index("system")
    assert set(themes.index) == {"categories", "bertopic", "lda", "nmf", "targets"} and (themes["status"] == "ok").all()
    lda = pd.read_csv(res / "themes" / "lda_tests.csv")
    lda_units = pd.read_csv(res / "themes" / "lda_units.csv")
    assert len(lda) == lda_units["selected"].sum() and "tone_p_permutation_holm" in lda.columns  # every testable topic
    untested = lda_units[~lda_units["selected"]]
    assert (untested["not_tested"] != "").all() and (
        lda_units.loc[lda_units["selected"], "not_tested"].fillna("") == ""
    ).all()
    cats = pd.read_csv(res / "themes" / "categories_tests.csv")
    assert "ALTELE" not in set(cats["unit"]) and "CULTURA_ARTE" in set(cats["unit"])  # ALTELE split (annotate refine)
    m0 = pd.read_csv(tmp_path / "data" / "mentions_rules.csv", keep_default_na=False)
    assert (m0.loc[m0["category_model"] == "ALTELE", "category_rule"] != "").all()
    uns = pd.read_csv(res / "unsupervised" / "tests.csv").set_index("representation")
    assert uns.loc["style", "p_permanova"] < 0.05  # planted: exclamation marks, second person
    assert {"vocabulary", "embeddings", "categories", "target themes"} <= set(uns.index)
    assert (res / "robustness" / "glmm.csv").exists() and (res / "primary" / "tests.csv").exists()
    summary = pd.read_csv(res / "classification" / "summary.csv")
    assert "embeddings" in set(summary["variant"])
    assert "Articles read by the measuring model" in (res / "tables" / "tab_corpus.tex").read_text()


def test_strata_compares_another_data_folder(ctx):
    """The stratum analysis reads a second data folder; here the main one, with two listed outlets as the stratum."""
    from dataclasses import replace

    from rona_outlets.analyses import strata
    from rona_outlets.analyses.base import Context
    from rona_outlets.data.loaders import InputData
    from rona_outlets.outlets import OutletRegistry

    table = ctx.registry.table.reset_index(drop=True).copy()
    listed = [o for o in ctx.registry.select(["@group=unreliable"]) if o not in ctx.excluded]
    table["stratum"] = np.where(table["outlet"].isin(listed[:3]), "mass", "")
    reg = OutletRegistry.from_frame(table.astype(str))
    s = replace(ctx.settings, strata=replace(ctx.settings.strata, data=str(ctx.data.data_dir)))
    c2 = Context(s, InputData(ctx.data.data_dir, reg, split=ctx.data.split, exclude=ctx.excluded), ctx.taxonomy,
                 ctx.store)  # fmt: skip
    t = strata.comparisons(c2, strata.other_data(c2))
    assert set(t["comparison"]) == {c.name for c in s.strata.comparisons} and t["p"].notna().any()
    tr = strata.transfer(c2, strata.other_data(c2))
    assert tr["called_unreliable"].between(0, 1).all()


def test_agreement_only_on_the_articles_both_models_read(tmp_path):
    """A second model that re-read a sample of the first model's passages is compared on that sample: the first
    model's other articles do not count as targets the second one missed."""
    from types import SimpleNamespace

    from rona_outlets.analyses import agreement as AG
    from rona_outlets.data import schema as S

    def m(articles, passages_per=2, targets=("a", "b")):
        rows = [{"article_id": f"x{i}", "passage_id": f"x{i}#{j}", "target": t, "category": "C", "polarity": "neg",
                 "group": RELIABLE if i % 2 else UNRELIABLE}
                for i in articles for j in range(passages_per) for t in targets]  # fmt: skip
        return pd.DataFrame(rows)

    frames = {"big": m(range(100)), "small": m(range(10))}
    written = {}
    store = SimpleNamespace(write=lambda name, key, t: written.setdefault(key, t))
    data = SimpleNamespace(sources=["big", "small"], mentions=lambda s: frames[s],
                           has=lambda kind, src=None: kind != S.ANNOTATED)  # fmt: skip
    AG.run(SimpleNamespace(data=data, store=store))
    row = written["pairs"].set_index("passages_of").loc["all"]
    assert row["articles"] == 10 and row["unlabeled_f1"] == 1.0 and row["targets_a"] == row["targets_b"] == 40
