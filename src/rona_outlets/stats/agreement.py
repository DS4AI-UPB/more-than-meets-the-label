"""Every agreement measure of the paper, computed with agreemint.

Three comparisons use it:

* label_agreement: one label per item (the coders with each other, the model with the coders), Krippendorff's
  alpha for nominal data with its 95% bootstrap interval, Cohen's kappa, Gwet's AC1 and observed agreement;
* target_agreement: the targets two models proposed in the same passages (Gemma and Qwen), matched exactly after
  normalization, as TASD tuples (target, category, polarity);
* lenient_matches: the targets the coders marked in random passages and those the model proposed, matched
  leniently (one target containing the other as whole words), as the coders' targets are often longer or
  shorter than the model's.

Targets are compared after collapsing spaces, folding case, removing punctuation and removing diacritics
(NORMALIZERS), so "Nicușor Dan" and "Nicusor Dan" are one target. A target repeated in one passage is one unit.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable, Mapping

import agreemint as am

from rona_outlets.text.normalize import strip_diacritics

NORMALIZERS = ("whitespace", "case", "punctuation", strip_diacritics)
VERSION = am.__version__

Tuples = Mapping[str, list[tuple[str, str, str]]]  # item -> [(target, category, polarity)]


def _quiet(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kw)


def _nan(v) -> float:
    return float("nan") if v is None else float(v)


def krippendorff_nominal(units: Iterable[Iterable]) -> float:
    """Krippendorff's alpha for nominal data from the values each unit received ('' counts as missing)."""
    units = [[None if v in ("", None) else v for v in u] for u in units]
    return float(_quiet(am.krippendorff_alpha, units, level="nominal"))


def label_agreement(a: Mapping[str, str], b: Mapping[str, str], bootstrap: int = 1000) -> dict:
    """Two annotators who gave one label per item ({item: label}), compared on the items both labelled."""
    items = sorted(i for i in set(a) & set(b) if a[i] not in ("", None) and b[i] not in ("", None))
    out = {"items": len(items)}
    if len(items) < 2:
        return {**out, **{k: float("nan") for k in ("alpha", "alpha_low", "alpha_high", "kappa", "ac1", "agreement")}}
    cats = sorted({a[i] for i in items} | {b[i] for i in items})
    ag = _quiet(am.Agreement, {"a": {i: a[i] for i in items}, "b": {i: b[i] for i in items}},
                am.labels(categories=cats, headline="krippendorff_alpha"), bootstrap=bootstrap)
    lo, hi = (_quiet(ag.alpha_interval).krippendorff_alpha_ci if bootstrap else (float("nan"),) * 2)
    return {**out, "alpha": _nan(_quiet(ag.alpha)), "alpha_low": _nan(lo), "alpha_high": _nan(hi),
            "kappa": _nan(_quiet(ag.cohen)), "ac1": _nan(_quiet(ag.gwet_ac1)), "agreement": _nan(_quiet(ag.observed))}


def _pair(data: dict, scheme, **kw):
    return _quiet(lambda: am.Agreement(data, scheme, bootstrap=0, **kw).pair(*data))


def target_agreement(a: Tuples, b: Tuples) -> dict:
    """Two models' targets in the same passages, matched exactly after normalization.

    unlabeled_f1: F1 of the targets alone (the category is an attribute, not part of the unit);
    labeled_f1: exact F1 of (target, category, polarity) tuples, as in TASD evaluation;
    category_agreement, polarity_agreement: on the targets both proposed.
    """
    items = sorted(set(a) | set(b))
    data = {"a": {i: list(a.get(i, [])) for i in items}, "b": {i: list(b.get(i, [])) for i in items}}
    if not any(data["a"].values()) and not any(data["b"].values()):
        return {"targets_a": 0, "targets_b": 0, "matched": 0, "unlabeled_f1": float("nan"),
                "labeled_f1": float("nan"), "category_agreement": float("nan"), "polarity_agreement": float("nan")}
    full = _pair(data, am.tasd(normalizers=NORMALIZERS))
    att = _pair(data, am.tasd(normalizers=NORMALIZERS).with_(attributes=("category",)))
    return {"targets_a": int(att["units_a"]), "targets_b": int(att["units_b"]), "matched": int(att["matched_pairs"]),
            "unlabeled_f1": _nan(att["detection_f1"]), "labeled_f1": _nan(full["exact_f1"]),
            "category_agreement": _nan(att.get("category_agreement")),
            "polarity_agreement": _nan(att.get("label_agreement_matched"))}


def _lenient_tp(data: dict, scheme) -> tuple[int, int, int]:
    """Units of each annotator and the lenient matches (pairs whose targets contain one another and, for a
    labelled scheme, whose labels agree), from agreemint's lenient F1, which has the denominator of exact F1."""
    m = _pair(data, scheme, lenient="containment")
    ua, ub = int(m["units_a"]), int(m["units_b"])
    f1 = m.get("lenient_f1")
    tp = 0 if f1 is None or (isinstance(f1, float) and math.isnan(f1)) else round(f1 * (ua + ub) / 2)
    return ua, ub, tp


def lenient_matches(human: list[tuple[str, str, str]], model: list[tuple[str, str, str]]) -> dict:
    """Targets of one passage marked by the coders and proposed by the model, matched leniently.

    matched: targets matched whatever their labels; category_matched, polarity_matched: matched targets whose
    category (polarity) also agrees, each from its own maximum matching.
    """
    if not human and not model:
        return {"human": 0, "model": 0, "matched": 0, "category_matched": 0, "polarity_matched": 0}

    def view(fields):
        return {"human": {"x": [tuple(t[k] for k in fields) for t in human]},
                "model": {"x": [tuple(t[k] for k in fields) for t in model]}}

    targets = {"human": {"x": [t[0] for t in human]}, "model": {"x": [t[0] for t in model]}}
    uh, um, tp = _lenient_tp(targets, am.ate(normalizers=NORMALIZERS))
    _, _, tp_c = _lenient_tp(view((0, 1)), am.tuples(["aspect", "category"], label="category", spans=["aspect"],
                                                     normalizers=NORMALIZERS))
    _, _, tp_p = _lenient_tp(view((0, 2)), am.atsa(normalizers=NORMALIZERS))
    return {"human": uh, "model": um, "matched": tp, "category_matched": min(tp_c, tp), "polarity_matched": min(tp_p, tp)}


def same_target(a: str, b: str) -> bool:
    """Whether two target strings match leniently (as in lenient_matches)."""
    return lenient_matches([(a, "c", "p")], [(b, "c", "p")])["matched"] == 1
