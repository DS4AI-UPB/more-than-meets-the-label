"""Settings of every analysis, loaded from a TOML file (``config/default.toml``)."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "default.toml"


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Paths:
    raw: Path = Path("data/raw")
    data: Path = Path("data")
    cleaning: Path = Path("data/cleaning")
    annotations: Path = Path("data/annotations")
    results: Path = Path("results")
    outlets: Path = Path("config/outlets.csv")
    macro_categories: Path = Path("config/macro_categories.json")
    taxonomy: Path = Path("config/taxonomy.json")
    prompts: Path = Path("config/prompts")
    other_split: Path = Path("config/other_split.json")


@dataclass(frozen=True)
class CleaningSettings:
    min_words: int = 50
    min_share: float = 0.03
    min_docs: int = 5
    keep_duplicates: bool = False
    # Sentence-level boilerplate: sentences repeated in long paragraphs that are never identical as a whole, such as a
    # copyright notice after a changing editor credit. On in config/default.toml, which gives the paper's corpus.
    sentence_boilerplate: bool = False
    sentence_min_share: float = 0.10
    sentence_min_docs: int = 20


@dataclass(frozen=True)
class VerificationSettings:
    period_start: str = "2026-01-01"
    period_end: str = "2026-09-30"
    max_outside_period: float = 0.01
    max_undated: float = 0.20
    max_cleaning_loss: float = 0.50
    max_failure: float = 0.02
    max_failure_gap: float = 0.01
    audit_articles: int = 5000


@dataclass(frozen=True)
class PassageSettings:
    prompt: str = "passage_selection_v1"
    max_passages: int = 5
    max_words: int = 300
    min_words: int = 40
    window_words: int = 1200
    random_control: int = 1
    random_control_share: float = 0.10


@dataclass(frozen=True)
class AspectSettings:
    prompt: str = "aspect_extraction_v1"


@dataclass(frozen=True)
class AnnotationSettings:
    """The measuring model and how it is asked."""

    source: str = "gemma4_31b"
    model: str = "google/gemma-4-31B-it"
    base_url: str = "http://127.0.0.1:8000/v1"
    api_key_env: str = ""
    structured: str = "json_schema"
    temperature: float = 0.0
    seed: int = 13
    max_tokens: int = 2048
    timeout: int = 600
    retries: int = 4
    concurrency: int = 48
    chat_template_kwargs: Mapping[str, Any] = field(default_factory=lambda: {"enable_thinking": False})
    per_outlet: int = 0
    min_words: int = 0
    outlets: tuple[str, ...] = ()
    passages_from: str = ""
    mask_titles: bool = True
    passages: PassageSettings = field(default_factory=PassageSettings)
    aspects: AspectSettings = field(default_factory=AspectSettings)


@dataclass(frozen=True)
class ClassificationSettings:
    per_outlet: int = 1000
    folds: int = 5
    max_features: int = 200_000
    variants: tuple[str, ...] = ("plain", "masked", "normalized", "entities", "content", "function", "masked_lead")
    leave_one_outlet_out: bool = True
    released_split: bool = True
    outlet_id_min_articles: int = 5
    outlet_id_test_size: float = 0.2
    top_features: int = 25
    heldout_repeats: int = 0


@dataclass(frozen=True)
class StyleSettings:
    per_outlet: int = 2000
    min_outlets: int = 3
    leave_one_out: bool = True
    sensitivity: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class VocabularySettings:
    min_outlets: int = 3
    top_terms: int = 30
    similarity_vocabulary: int = 5000
    neighbour_permutations: int = 100_000
    signature_top: int = 8
    signature_min_count: int = 20
    matched_min_articles: int = 0
    matched_tokens: int = 0


@dataclass(frozen=True)
class Specification:
    name: str
    macros: str | tuple[str, ...] = "all"
    min_outlet_articles: int = 10
    min_outlet_mentions: int = 10
    fallback_to_suggested: bool = False
    split_macros: tuple[str, ...] = ()
    assignment: str = "dominant"


@dataclass(frozen=True)
class OutletTestSettings:
    permutations: int = 10_000
    bootstrap: int = 2000
    exact: bool = False  # exact p of the studentized tests on the observed data (outletwise >= 0.2)


@dataclass(frozen=True)
class TopicSettings:
    specifications: tuple[str, ...] = ("main", "strict")


@dataclass(frozen=True)
class ToneSettings:
    specifications: tuple[str, ...] = ("main", "strict")


@dataclass(frozen=True)
class PowerSettings:
    specification: str = "power"
    sesoi: float = 0.05
    sesoi_relative: float = 0.0
    power: float = 0.8
    reps: int = 200
    permutations: int = 499
    step: float = 0.01
    max_effect: float = 0.30
    bootstrap: int = 4000
    ci_level: float = 0.90
    shift: str = "additive"


@dataclass(frozen=True)
class ModelSettings:
    primary: str = "gemma4_31b"
    specification: str = "strict"
    names: Mapping[str, str] = field(default_factory=lambda: {"gemma4_31b": "Gemma 4 31B"})


@dataclass(frozen=True)
class GroupDefinition:
    name: str
    reliable: tuple[str, ...] = ("@group=reliable",)
    unreliable: tuple[str, ...] = ("@group=unreliable",)


@dataclass(frozen=True)
class RobustnessSettings:
    specification: str = "main"
    jackknife_permutations: int = 2000
    wild_bootstrap: int = 9999
    group_definitions: tuple[GroupDefinition, ...] = ()
    common_window: tuple[str, ...] = ()
    leave_two_out: tuple[str, ...] = ()
    month_adjusted: bool = True
    thresholds: tuple[int, ...] = (30, 100)
    betabinomial_bootstrap: int = 999


PRECISIONS = ("auto", "float32", "float16", "bfloat16")


@dataclass(frozen=True)
class EmbeddingSettings:
    name: str = "bge_m3"
    model: str = "BAAI/bge-m3"
    max_length: int = 512
    batch_size: int = 64
    precision: str = "auto"
    article_words: int = 300
    dimensions: int = 256
    chunk: int = 20_000

    def __post_init__(self):
        if self.precision not in PRECISIONS:
            raise ConfigError(f"[embeddings] precision must be one of {PRECISIONS}")


@dataclass(frozen=True)
class BertopicSettings:
    reduce: str = "umap"
    components: int = 5
    neighbors: int = 15
    min_cluster_size: int = 150
    topics: int = 30
    outliers: str = "nearest"


@dataclass(frozen=True)
class TopicModelSettings:
    topics: int = 30


@dataclass(frozen=True)
class TargetThemeSettings:
    themes: int = 50
    min_mentions: int = 1
    max_cluster: int = 6000
    context_weight: float = 0.5


@dataclass(frozen=True)
class ThemeSettings:
    min_share: float = 0.0
    min_count: int = 30
    min_outlets: int = 3
    systems: tuple[str, ...] = ("categories", "bertopic", "lda", "nmf", "targets")
    fit_sample: int = 60_000
    vocabulary: int = 20_000
    top_words: int = 10
    stability_runs: int = 3
    bertopic: BertopicSettings = field(default_factory=BertopicSettings)
    lda: TopicModelSettings = field(default_factory=TopicModelSettings)
    nmf: TopicModelSettings = field(default_factory=TopicModelSettings)
    targets: TargetThemeSettings = field(default_factory=TargetThemeSettings)


@dataclass(frozen=True)
class UnsupervisedSettings:
    per_outlet: int = 2000
    permutations: int = 9999
    max_k: int = 8
    neighbours: int = 10
    knn_sample: int = 20_000
    function_words: int = 150


@dataclass(frozen=True)
class TransformerSettings:
    models: tuple[str, ...] = (
        "dumitrescustefan/bert-base-romanian-cased-v1",
        "readerbench/RoBERT-base",
        "FacebookAI/xlm-roberta-base",
    )
    variant: str = "masked"
    epochs: int = 5
    early_stopping: bool = True
    validation: float = 0.1
    evals_per_epoch: int = 2
    patience: int = 2
    learning_rate: float = 2e-5
    batch_size: int = 16
    micro_batch_size: int = 0
    eval_batch_size: int = 128
    gradient_checkpointing: bool = False
    precision: str = "auto"
    max_length: int = 512
    warmup: float = 0.1
    probe_outlets: bool = True

    def __post_init__(self):
        micro = self.micro_batch_size or self.batch_size
        if micro < 1 or self.batch_size % micro:
            raise ConfigError("[transformer] micro_batch_size must divide batch_size")
        if self.precision not in PRECISIONS:
            raise ConfigError(f"[transformer] precision must be one of {PRECISIONS}")
        if self.eval_batch_size < 1:
            raise ConfigError("[transformer] eval_batch_size must be at least 1")
        if not 0 < self.validation < 0.5 or self.evals_per_epoch < 1 or self.patience < 1 or self.epochs < 1:
            raise ConfigError(
                "[transformer] needs 0 < validation < 0.5, evals_per_epoch >= 1, patience >= 1 and epochs >= 1"
            )


@dataclass(frozen=True)
class SampleSettings:
    exclude: tuple[str, ...] = ()


@dataclass(frozen=True)
class StratumComparison:
    name: str
    reliable: tuple[str, ...] = ("@group=reliable",)
    unreliable: tuple[str, ...] = ("@stratum=mass",)
    label_a: str = "established newsrooms"
    label_b: str = "mass-audience listed outlets"


@dataclass(frozen=True)
class StrataSettings:
    data: str = ""
    comparisons: tuple[StratumComparison, ...] = ()


@dataclass(frozen=True)
class CalibrationSettings:
    """How the outlet-level tests behave with the observed group sizes and dispersions (analyses/calibration.py)."""

    specification: str = "main"
    sims: int = 2000
    permutations: int = 999
    wild_reps: int = 999
    alpha: float = 0.05
    mde: bool = True
    mde_reps: int = 200
    mde_step: float = 0.01
    mde_max: float = 0.30
    null_mean: str = "all"
    hold: str = "concentration"
    sensitivity: bool = True
    tail_alphas: tuple[float, ...] = (0.01, 0.005)

    def __post_init__(self):
        if self.null_mean not in ("all", "a", "b"):
            raise ConfigError(f"[calibration] null_mean must be all, a or b, not {self.null_mean!r}")
        if self.hold not in ("concentration", "variance"):
            raise ConfigError(f"[calibration] hold must be concentration or variance, not {self.hold!r}")


@dataclass(frozen=True)
class SimstudySettings:
    """The general simulation study of the outlet-level tests (analyses/simstudy.py, stats/simstudy.py)."""

    designs: tuple = ((5, 5), (10, 10), (21, 10), (42, 20))
    ratios: tuple[float, ...] = (1.0, 4.0, 16.0)
    volume_sd: tuple[float, ...] = (0.0, 1.5)
    rho: tuple[float, ...] = (-0.5, 0.0, 0.5)
    distributions: tuple[str, ...] = ("beta", "logitnormal", "mixture")
    mean: float = 0.30
    tau: float = 0.05
    median_n: float = 500.0
    min_n: int = 10
    sims: int = 1000
    power_sims: int = 400
    interval_sims: int = 200
    effect: float = 1.0
    glmm_sims: int = 200
    glmm_designs: tuple = ((21, 10), (10, 10))
    permutations: int = 999
    wild_reps: int = 999
    alpha: float = 0.05
    calibrated_outer: int = 300
    calibrated_inner: int = 199
    calibrated_designs: tuple = ((21, 10), (10, 10))
    calibrated_ratios: tuple[float, ...] = (4.0, 16.0)
    calibrated_volume_sd: float = 1.5
    tail_designs: tuple = ((21, 10),)
    tail_sims: int = 2000
    tail_permutations: int = 1999
    tail_alphas: tuple[float, ...] = (0.05, 0.01, 0.005)
    bootstrap_outer: int = 200
    bootstrap_reps: int = 99
    workers: int = 0

    def __post_init__(self):
        unknown = set(self.distributions) - {"beta", "logitnormal", "mixture"}
        if unknown:
            raise ConfigError(f"[simstudy] unknown distributions {sorted(unknown)}")
        if any(abs(r) >= 1 for r in self.rho):
            raise ConfigError("[simstudy] rho must lie in (-1, 1)")


@dataclass(frozen=True)
class PrimarySettings:
    tests: tuple[str, ...] = ()


@dataclass(frozen=True)
class SelectionSettings:
    specification: str = "strict"


@dataclass(frozen=True)
class ValidationSettings:
    design: str = "outlet_polarity"
    per_outlet: int = 30
    recall_per_outlet: int = 10
    double_coded: float = 0.3
    bootstrap: int = 1000
    sample_size: int = 300
    min_per_stratum: int = 5


@dataclass(frozen=True)
class Settings:
    seed: int = 13
    root: Path = REPO_ROOT
    paths: Paths = field(default_factory=Paths)
    classification: ClassificationSettings = field(default_factory=ClassificationSettings)
    style: StyleSettings = field(default_factory=StyleSettings)
    vocabulary: VocabularySettings = field(default_factory=VocabularySettings)
    specifications: Mapping[str, Specification] = field(default_factory=dict)
    outlet_tests: OutletTestSettings = field(default_factory=OutletTestSettings)
    topics: TopicSettings = field(default_factory=TopicSettings)
    tone: ToneSettings = field(default_factory=ToneSettings)
    power: PowerSettings = field(default_factory=PowerSettings)
    models: ModelSettings = field(default_factory=ModelSettings)
    robustness: RobustnessSettings = field(default_factory=RobustnessSettings)
    validation: ValidationSettings = field(default_factory=ValidationSettings)
    selection: SelectionSettings = field(default_factory=SelectionSettings)
    embeddings: EmbeddingSettings = field(default_factory=EmbeddingSettings)
    themes: ThemeSettings = field(default_factory=ThemeSettings)
    unsupervised: UnsupervisedSettings = field(default_factory=UnsupervisedSettings)
    transformer: TransformerSettings = field(default_factory=TransformerSettings)
    primary: PrimarySettings = field(default_factory=PrimarySettings)
    sample: SampleSettings = field(default_factory=SampleSettings)
    calibration: CalibrationSettings = field(default_factory=CalibrationSettings)
    simstudy: SimstudySettings = field(default_factory=SimstudySettings)
    strata: StrataSettings = field(default_factory=StrataSettings)
    cleaning: CleaningSettings = field(default_factory=CleaningSettings)
    verification: VerificationSettings = field(default_factory=VerificationSettings)
    annotation: AnnotationSettings = field(default_factory=AnnotationSettings)

    def path(self, name: str) -> Path:
        p = Path(getattr(self.paths, name))
        if p.is_absolute():
            return p
        project_owned = ("raw", "data", "cleaning", "annotations", "results")
        if not (self.root / p).exists() and (REPO_ROOT / p).exists() and name not in project_owned:
            return REPO_ROOT / p
        return self.root / p

    def spec(self, name: str) -> Specification:
        try:
            return self.specifications[name]
        except KeyError:
            raise ConfigError(f"unknown specification {name!r}; defined: {sorted(self.specifications)}") from None

    def model_name(self, source: str) -> str:
        return self.models.names.get(source, source)

    def with_paths(self, **changes: Any) -> Settings:
        from dataclasses import replace

        return replace(self, paths=replace(self.paths, **{k: Path(v) for k, v in changes.items() if v is not None}))


_TUPLE_FIELDS = {
    "variants",
    "designs",
    "ratios",
    "volume_sd",
    "rho",
    "distributions",
    "glmm_designs",
    "calibrated_designs",
    "calibrated_ratios",
    "tail_designs",
    "tail_alphas",
    "thresholds",
    "specifications",
    "split_macros",
    "reliable",
    "unreliable",
    "outlets",
    "systems",
    "models",
    "common_window",
    "tests",
    "exclude",
    "leave_two_out",
}


def _coerce(name: str, value: Any) -> Any:
    if name in _TUPLE_FIELDS and isinstance(value, list):
        return tuple(value)
    if name == "macros" and isinstance(value, list):
        return tuple(value)
    return value


def _build(cls, values: Mapping[str, Any], where: str):
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(values) - known)
    if unknown:
        raise ConfigError(f"[{where}]: unknown key(s) {unknown}; allowed: {sorted(known)}")
    return cls(**{k: _coerce(k, v) for k, v in values.items()})


def _read(path: Path) -> dict:
    with open(path, "rb") as f:
        try:
            return tomllib.load(f)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"{path}: {exc}") from exc


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_settings(path: str | Path | None = None) -> Settings:
    """config/default.toml, overridden by the given TOML file (which only needs the values that change)."""
    path = Path(path) if path else DEFAULT_CONFIG
    if not path.exists():
        raise ConfigError(f"settings file not found: {path}")
    raw = _read(path)
    if path.resolve() != DEFAULT_CONFIG.resolve():
        base = _read(DEFAULT_CONFIG)
        _check_keys(raw, path)
        raw = _merge(base, raw)
    root = path.resolve().parent.parent if path.resolve().parent.name == "config" else path.resolve().parent
    _check_keys(raw, path)
    kw: dict[str, Any] = {"root": root}
    simple = {
        "paths": Paths,
        "classification": ClassificationSettings,
        "vocabulary": VocabularySettings,
        "outlet_tests": OutletTestSettings,
        "topics": TopicSettings,
        "tone": ToneSettings,
        "power": PowerSettings,
        "validation": ValidationSettings,
        "selection": SelectionSettings,
        "embeddings": EmbeddingSettings,
        "unsupervised": UnsupervisedSettings,
        "transformer": TransformerSettings,
        "primary": PrimarySettings,
        "sample": SampleSettings,
        "calibration": CalibrationSettings,
        "simstudy": SimstudySettings,
        "cleaning": CleaningSettings,
        "verification": VerificationSettings,
    }
    for section, cls in simple.items():
        if section in raw:
            kw[section] = _build(cls, raw[section], section)
    if "seed" in raw:
        kw["seed"] = int(raw["seed"])
    if "style" in raw:
        s = dict(raw["style"])
        sens = {k: tuple(v) for k, v in s.pop("sensitivity", {}).items()}
        kw["style"] = _build(StyleSettings, {**s, "sensitivity": sens}, "style")
    if "models" in raw:
        kw["models"] = _build(ModelSettings, raw["models"], "models")
    if "specifications" in raw:
        kw["specifications"] = {
            name: _build(Specification, {"name": name, **v}, f"specifications.{name}")
            for name, v in raw["specifications"].items()
        }
    if "robustness" in raw:
        r = dict(raw["robustness"])
        defs = tuple(_build(GroupDefinition, d, "robustness.group_definitions") for d in r.pop("group_definitions", []))
        kw["robustness"] = _build(RobustnessSettings, {**r, "group_definitions": defs}, "robustness")
    if "strata" in raw:
        st = dict(raw["strata"])
        comps = tuple(_build(StratumComparison, c, "strata.comparisons") for c in st.pop("comparisons", []))
        kw["strata"] = _build(StrataSettings, {**st, "comparisons": comps}, "strata")
    if "themes" in raw:
        t = dict(raw["themes"])
        subs = {
            "bertopic": _build(BertopicSettings, t.pop("bertopic", {}), "themes.bertopic"),
            "lda": _build(TopicModelSettings, t.pop("lda", {}), "themes.lda"),
            "nmf": _build(TopicModelSettings, t.pop("nmf", {}), "themes.nmf"),
            "targets": _build(TargetThemeSettings, t.pop("targets", {}), "themes.targets"),
        }
        kw["themes"] = _build(ThemeSettings, {**t, **subs}, "themes")
    if "annotation" in raw:
        a = dict(raw["annotation"])
        passages = _build(PassageSettings, a.pop("passages", {}), "annotation.passages")
        aspects = _build(AspectSettings, a.pop("aspects", {}), "annotation.aspects")
        kw["annotation"] = _build(AnnotationSettings, {**a, "passages": passages, "aspects": aspects}, "annotation")
    settings = Settings(**kw)
    _check(settings)
    return settings


def _check_keys(raw: dict, path: Path) -> None:
    allowed = {f.name for f in fields(Settings)} - {"root"}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ConfigError(f"{path}: unknown section(s) {unknown}")


def _check(s: Settings) -> None:
    """Cross-references between sections."""
    used = (
        list(s.topics.specifications)
        + list(s.tone.specifications)
        + [
            s.power.specification,
            s.models.specification,
            s.robustness.specification,
            s.selection.specification,
            s.calibration.specification,
        ]
    )
    for name in used:
        s.spec(name)
    for name, sp in s.specifications.items():
        if sp.assignment not in ("dominant", "fractional"):
            raise ConfigError(f"[specifications.{name}] assignment must be 'dominant' or 'fractional'")
    if s.power.shift not in ("additive", "logit"):
        raise ConfigError("[power] shift must be 'additive' or 'logit'")
    for v in s.classification.variants:
        if v not in ("plain", "masked", "normalized", "entities", "content", "function", "masked_lead"):
            raise ConfigError(f"[classification] unknown variant {v!r}")
    unknown_systems = set(s.themes.systems) - {"categories", "bertopic", "lda", "nmf", "targets"}
    if unknown_systems:
        raise ConfigError(f"[themes] unknown systems {sorted(unknown_systems)}")
    if s.themes.bertopic.reduce not in ("umap", "pca") or s.themes.bertopic.outliers not in ("nearest", "keep"):
        raise ConfigError("[themes.bertopic] reduce must be 'umap' or 'pca', outliers 'nearest' or 'keep'")
    if s.transformer.variant not in ("plain", "masked", "normalized", "entities"):
        raise ConfigError(f"[transformer] unknown variant {s.transformer.variant!r}")
    a = s.annotation
    if a.structured not in ("json_schema", "json_object", "none"):
        raise ConfigError("[annotation] structured must be 'json_schema', 'json_object' or 'none'")
    if not 0 <= a.passages.random_control_share <= 1:
        raise ConfigError("[annotation.passages] random_control_share must be between 0 and 1")
    if a.passages_from == a.source:
        raise ConfigError("[annotation] passages_from must name another source")
    if not a.source.replace("_", "").replace("-", "").isalnum():
        raise ConfigError(f"[annotation] source {a.source!r}: letters, digits, '_' and '-' only (it names files)")


def as_dict(obj: Any) -> Any:
    if is_dataclass(obj):
        return {f.name: as_dict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Mapping):
        return {str(k): as_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [as_dict(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj
