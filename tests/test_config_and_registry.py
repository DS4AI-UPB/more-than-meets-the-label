"""Settings, the outlet registry and its selectors, the taxonomy."""

import pandas as pd
import pytest

from rona_outlets.config import ConfigError, load_settings
from rona_outlets.outlets import OutletRegistry, attach_group
from rona_outlets.taxonomy import Taxonomy


def test_default_settings_reproduce_the_manuscript():
    s = load_settings()
    assert s.seed == 13 and s.classification.per_outlet == 1000 and s.outlet_tests.permutations == 10_000
    assert s.spec("main").min_outlet_articles == 10 and s.spec("strict").macros == "substantive"
    assert s.power.sesoi == 0.05 and s.power.reps == 200
    assert s.path("outlets").exists() and s.path("macro_categories").exists()


def test_unknown_keys_and_specifications_are_errors(tmp_path):
    (tmp_path / "a.toml").write_text("[power]\nsesio = 0.05\n")
    with pytest.raises(ConfigError, match="sesio"):
        load_settings(tmp_path / "a.toml")
    (tmp_path / "b.toml").write_text('[power]\nspecification = "nope"\n')
    with pytest.raises(ConfigError, match="nope"):
        load_settings(tmp_path / "b.toml")
    (tmp_path / "c.toml").write_text("[robustnes]\n")
    with pytest.raises(ConfigError, match="robustnes"):
        load_settings(tmp_path / "c.toml")


def test_the_real_registry_matches_the_manuscript():
    reg = OutletRegistry.from_csv(load_settings().path("outlets"))
    groups = pd.Series(reg.groups()).value_counts()
    # 21 established outlets (recorder.ro added on 2026-10-13); 13 listed outlets of the corpus, the six
    # mass-audience listed outlets of the stratum (added on 2026-10-24) and the five listed news sites the crawl list
    # missed (stratum = late, added on 2026-10-25)
    assert groups["reliable"] == 21 and groups["unreliable"] == 24
    assert len(reg.select(["@stratum=mass"])) == 6 and len(reg.select(["@stratum=late"])) == 5
    assert len(reg.select(["@group=unreliable", "-@stratum=mass", "-@stratum=late"])) == 13
    assert reg.select(["@agency"]) == ["mediafax.ro", "rador.ro", "agerpres.ro"]
    assert set(reg.select(["@mbfc_rating=high"])) == {"news.ro", "digi24.ro", "hotnews.ro", "agerpres.ro"}
    assert set(reg.select(["@corroborated_by"])) == {"flux24.ro", "gandeste.org", "activenews.ro", "cunoastelumea.ro"}
    assert set(reg.select(["@non_news"])) == {"infopuls.ro", "obiectiv.info", "cunoastelumea.ro"}
    assert reg.select(["@crawl_dated"]) == []  # luju.ro re-dated from its bylines, agerpres.ro's match its URLs
    news = reg.select(["@group=unreliable", "-@non_news", "-@stratum=mass", "-@stratum=late"])
    assert len(news) == 10 and "infopuls.ro" not in news
    assert len(reg.select(["@group=unreliable", "-@non_news", "-@stratum=mass"])) == 15
    assert "Pro TV" in reg.aliases("stirileprotv.ro")


def test_regroup_and_attach_group():
    reg = OutletRegistry.from_frame(
        pd.DataFrame(
            {
                "outlet": ["a.ro", "b.ro", "c.ro"],
                "group": ["reliable", "unreliable", "unreliable"],
                "agency": ["true", "false", "false"],
            }
        )
    )
    assert reg.regroup(["@agency"], ["c.ro"]) == {"a.ro": "reliable", "c.ro": "unreliable"}
    with pytest.raises(ValueError, match="both"):
        reg.regroup(["a.ro"], ["a.ro"])
    df = pd.DataFrame({"outlet": ["a.ro", "b.ro"], "group": ["reliable", "reliable"]})
    with pytest.raises(ValueError, match="disagrees"):
        attach_group(df, reg)
    with pytest.raises(ValueError, match="missing from the registry"):
        attach_group(pd.DataFrame({"outlet": ["zzz.ro"]}), reg)
    with pytest.raises(KeyError):
        reg.select(["@nonexistent"])


def test_taxonomy_units_and_split():
    s = load_settings()
    tax = Taxonomy.load(s.path("macro_categories"), s.path("taxonomy"))
    assert len(tax.units("all")) == 8 and "OTHER" not in tax.units("substantive")
    split = tax.units("all", ("IDENTITY_VALUES",))
    assert "SUVERANITATE_IDENTITATE" in split and "RELIGIE_VALORI" in split and "IDENTITY_VALUES" not in split
    assert tax.unit_of(("IDENTITY_VALUES",))["RELIGIE_VALORI"] == "RELIGIE_VALORI"
    assert tax.unit_of()["RELIGIE_VALORI"] == "IDENTITY_VALUES"
    assert tax.short("ECONOMY") == "Economy, public finance, infrastructure"


# ------------------------------------------------------------------ the preparation and annotation settings
def test_annotation_settings_load_and_are_checked(tmp_path):
    from rona_outlets.config import ConfigError, load_settings

    s = load_settings()
    assert s.annotation.model == "google/gemma-4-31B-it" and s.models.primary == s.annotation.source
    assert s.annotation.passages.prompt == "passage_selection_v1" and s.annotation.chat_template_kwargs == {
        "enable_thinking": False
    }
    assert s.path("prompts").is_dir() and s.path("taxonomy").exists()
    bad = tmp_path / "bad.toml"
    bad.write_text('[annotation]\nstructured = "xml"\n')
    with pytest.raises(ConfigError, match="structured"):
        load_settings(bad)
    bad.write_text("[annotation.passages]\nrandom_controls = 1\n")
    with pytest.raises(ConfigError, match="unknown key"):
        load_settings(bad)
    bad.write_text('[annotation]\nsource = "gemma 4"\n')
    with pytest.raises(ConfigError, match="source"):
        load_settings(bad)


def test_plan_unpacked_one_folder_too_deep_is_pointed_out(tmp_path):
    import shutil

    from rona_outlets.annotation.scope import PlanError, RunFolder
    from rona_outlets.files import unpacked_too_deep

    data = tmp_path / "data"
    folder = RunFolder(data / "annotations" / "gemma4_31b")
    with pytest.raises(PlanError, match="annotate plan"):
        folder.scope()
    for nested in (data / "data", data / "rona-outlets" / "data"):
        (nested / "annotations" / "gemma4_31b").mkdir(parents=True)
        (nested / "annotations" / "gemma4_31b" / "scope.csv").write_text("article_id\n1\n")
        with pytest.raises(PlanError, match="one folder too deep") as err:
            folder.scope()
        assert str(nested) in str(err.value) and "robocopy" in str(err.value)
        shutil.rmtree(data / nested.relative_to(data).parts[0])
    assert unpacked_too_deep(data / "factcheck" / "trusted2026" / "units.csv") == ""
