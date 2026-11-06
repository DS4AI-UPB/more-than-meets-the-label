"""RQ1: lexical probe with random and outlet-held-out evaluation, and outlet identification."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from rona_outlets.analyses.base import Context
from rona_outlets.config import ClassificationSettings
from rona_outlets.data import schema as S
from rona_outlets.outlets import GROUPS, RELIABLE, UNRELIABLE
from rona_outlets.text.masking import mask_capitalized, mask_outlet_names
from rona_outlets.text.normalize import normalize_romanian, strip_diacritics
from rona_outlets.text.stopwords import content_text, function_text
from rona_outlets.utils.sampling import balance_groups, cap_per_outlet

log = logging.getLogger("rona_outlets")
NAME = "classification"
VARIANTS = {
    "plain": "As is",
    "masked": "Outlet names masked",
    "normalized": "Outlet names masked, no diacritics",
    "entities": "Outlet names and capitalized words masked",
    "content": "Outlet names masked, no diacritics, function words removed",
    "function": "Function words only",
    "masked_lead": "Outlet names masked, title and first 300 words",
}
LEAD_WORDS = 300
REPEAT_VARIANTS = ("plain", "masked")
SPLITS = ("train", "dev", "test")
SPLIT_RATIOS = (0.7, 0.15, 0.15)


def probe_texts(articles: pd.DataFrame) -> pd.Series:
    return normalize_romanian(articles["title"] + "\n" + articles["text"])


def variant_texts(texts: pd.Series, outlets, variant: str) -> pd.Series:
    """The texts as one variant sees them."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    if variant != "plain":
        texts = mask_outlet_names(texts, outlets)
    if variant == "normalized":
        texts = texts.map(strip_diacritics)
    if variant == "content":
        texts = texts.map(content_text)
    if variant == "function":
        texts = texts.map(function_text)
    if variant == "entities":
        texts = texts.map(mask_capitalized)
    if variant == "masked_lead":
        texts = texts.map(lead_text)
    return texts


def lead_text(text: str, words: int = LEAD_WORDS) -> str:
    title, _, body = str(text).partition("\n")
    return title + "\n" + " ".join(body.split()[:words])


def make_classifier(max_features: int) -> Pipeline:
    return make_pipeline(
        TfidfVectorizer(
            ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True, max_features=max_features, lowercase=True
        ),
        LogisticRegression(max_iter=3000, C=4.0, solver="liblinear"),
    )


def make_outlet_identifier(max_features: int) -> Pipeline:
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True, max_features=max_features),
        LinearSVC(C=0.5),
    )


def labels(df: pd.DataFrame) -> np.ndarray:
    return (df["group"] == UNRELIABLE).astype(int).to_numpy()


def recall_by_group(y: np.ndarray, pred: np.ndarray) -> dict:
    out = {}
    for g, v in ((RELIABLE, 0), (UNRELIABLE, 1)):
        m = y == v
        out[f"recall_{g}"] = float((pred[m] == v).mean()) if m.any() else float("nan")
    out["balanced_accuracy"] = float(np.nanmean([out[f"recall_{g}"] for g in GROUPS]))
    return out


def cross_validate_full(df: pd.DataFrame, splitter, max_features: int, groups=None):
    y = labels(df)
    scores, preds, probs = [], np.full(len(df), -1), np.full(len(df), np.nan)
    fold_of, folds = np.full(len(df), -1), []
    for i, (train, test) in enumerate(splitter.split(df["text"], y, groups)):
        model = make_classifier(max_features).fit(df["text"].iloc[train], y[train])
        pr = model.predict_proba(df["text"].iloc[test])[:, list(model.classes_).index(1)]
        p = model.predict(df["text"].iloc[test])
        preds[test], probs[test], fold_of[test] = p, pr, i
        scores.append(f1_score(y[test], p, average="macro"))
        folds.append(test)
    return np.array(scores), preds, probs, fold_of, folds


def cross_validate(df: pd.DataFrame, splitter, max_features: int, groups=None):
    scores, preds, _, _, folds = cross_validate_full(df, splitter, max_features, groups)
    return scores, preds, folds


def sd(x) -> float:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")


def ranking(y: np.ndarray, prob: np.ndarray, fold: np.ndarray) -> dict:
    ok = ~np.isnan(prob)
    out = {"auroc": np.nan, "auprc": np.nan, "auroc_mean": np.nan, "auroc_sd": np.nan, "auprc_mean": np.nan}
    if not ok.any() or len(np.unique(y[ok])) < 2:
        return out
    out["auroc"] = float(roc_auc_score(y[ok], prob[ok]))
    out["auprc"] = float(average_precision_score(y[ok], prob[ok]))
    per_roc, per_prc = [], []
    for f in np.unique(fold[ok]):
        m = ok & (fold == f)
        if len(np.unique(y[m])) == 2:
            per_roc.append(roc_auc_score(y[m], prob[m]))
            per_prc.append(average_precision_score(y[m], prob[m]))
    if per_roc:
        out.update(auroc_mean=float(np.mean(per_roc)), auroc_sd=sd(per_roc), auprc_mean=float(np.mean(per_prc)))
    return out


def outlet_weighted(outlet, group, y: np.ndarray, pred: np.ndarray, prob: np.ndarray | None = None) -> dict:
    pred = np.asarray(pred)
    prob = None if prob is None else np.asarray(prob, float)
    score = pred.astype(float) if prob is None or np.isnan(prob).all() else prob
    d = pd.DataFrame({"outlet": np.asarray(outlet), "group": np.asarray(group), "correct": pred == y, "score": score})
    per = d.groupby(["group", "outlet"]).agg(recall=("correct", "mean"), score=("score", "mean")).reset_index()
    per["outlet_correct"] = (per["score"] >= 0.5) == (per["group"] == UNRELIABLE)
    out = {}
    for g in GROUPS:
        x = per[per["group"] == g]
        out[f"outlets_{g}"] = int(len(x))
        out[f"outlet_recall_{g}"] = float(x["recall"].mean()) if len(x) else np.nan
        out[f"outlet_accuracy_{g}"] = float(x["outlet_correct"].mean()) if len(x) else np.nan
    out["outlet_recall_mean"] = float(np.nanmean([out[f"outlet_recall_{g}"] for g in GROUPS]))
    out["outlet_accuracy"] = float(per["outlet_correct"].mean()) if len(per) else np.nan
    return out


@dataclass
class VariantResult:
    variant: str
    random_scores: np.ndarray
    heldout_scores: np.ndarray
    heldout_k: int
    folds: pd.DataFrame
    per_outlet: pd.DataFrame
    confusion: pd.DataFrame
    recall: dict
    predictions: pd.DataFrame
    identification: dict = field(default_factory=dict)
    top_features: pd.DataFrame | None = None


def evaluate(
    df: pd.DataFrame, s: ClassificationSettings, seed: int, variant: str = "plain", identify: bool = True
) -> VariantResult:
    """Evaluations A and B (and outlet identification) on a prepared frame: capped, balanced, shuffled."""
    y = labels(df)
    a_scores, a_preds, a_probs, a_fold, _ = cross_validate_full(
        df, StratifiedKFold(s.folds, shuffle=True, random_state=seed), s.max_features
    )
    k_group = int(min(s.folds, df.groupby("group")["outlet"].nunique().min()))
    splitter = StratifiedGroupKFold(k_group, shuffle=True, random_state=seed)
    b_scores, b_preds, b_probs, b_fold, test_sets = cross_validate_full(df, splitter, s.max_features, df["outlet"])
    fold_rows = []
    for i, test in enumerate(test_sets):
        part = df.iloc[test]
        fold_rows.append(
            {
                "fold": i + 1,
                "macro_f1": b_scores[i],
                "articles": len(part),
                "heldout_reliable": ", ".join(sorted(part.loc[part["group"] == RELIABLE, "outlet"].unique())),
                "heldout_unreliable": ", ".join(sorted(part.loc[part["group"] == UNRELIABLE, "outlet"].unique())),
            }
        )
    confusion = (
        pd.DataFrame(
            {"true": np.where(y == 1, UNRELIABLE, RELIABLE), "predicted": np.where(b_preds == 1, UNRELIABLE, RELIABLE)}
        )
        .value_counts()
        .rename("articles")
        .reset_index()
    )
    per_outlet = (
        pd.DataFrame({"outlet": df["outlet"], "group": df["group"], "correct": b_preds == y, "prob": b_probs})
        .groupby(["group", "outlet"])
        .agg(articles=("correct", "size"), correct=("correct", "sum"), mean_prob_unreliable=("prob", "mean"))
        .reset_index()
    )
    per_outlet["accuracy"] = per_outlet["correct"] / per_outlet["articles"]
    ids = df["article_id"].to_numpy()
    predictions = pd.concat(
        [
            pd.DataFrame(
                {
                    "article_id": ids,
                    "evaluation": "random",
                    "fold": a_fold,
                    "prediction": a_preds,
                    "prob_unreliable": np.round(a_probs, 5),
                }
            ),
            pd.DataFrame(
                {
                    "article_id": ids,
                    "evaluation": "outlets_held_out",
                    "fold": b_fold,
                    "prediction": b_preds,
                    "prob_unreliable": np.round(b_probs, 5),
                }
            ),
        ],
        ignore_index=True,
    )
    result = VariantResult(
        variant,
        a_scores,
        b_scores,
        k_group,
        pd.DataFrame(fold_rows),
        per_outlet[["group", "outlet", "articles", "correct", "accuracy", "mean_prob_unreliable"]],
        confusion,
        recall_by_group(y, b_preds),
        predictions[predictions["fold"] >= 0].reset_index(drop=True),
    )
    if identify:
        result.identification = identify_outlets(df, s, seed)
    if s.top_features:
        result.top_features = top_features(df, s.max_features, s.top_features)
    return result


def identify_outlets(df: pd.DataFrame, s: ClassificationSettings, seed: int) -> dict:
    sid = df[df.groupby("outlet")["outlet"].transform("size") >= s.outlet_id_min_articles]
    tr, te = train_test_split(sid, test_size=s.outlet_id_test_size, stratify=sid["outlet"], random_state=seed)
    model = make_outlet_identifier(s.max_features).fit(tr["text"], tr["outlet"])
    return {
        "accuracy": float(accuracy_score(te["outlet"], model.predict(te["text"]))),
        "majority": float(te["outlet"].value_counts(normalize=True).iloc[0]),
        "outlets": int(sid["outlet"].nunique()),
        "test_articles": int(len(te)),
    }


def top_features(df: pd.DataFrame, max_features: int, k: int) -> pd.DataFrame:
    model = make_classifier(max_features).fit(df["text"], labels(df))
    names = model.named_steps["tfidfvectorizer"].get_feature_names_out()
    coef = model.named_steps["logisticregression"].coef_[0]
    order = np.argsort(coef)
    return pd.concat(
        [
            pd.DataFrame({"towards": UNRELIABLE, "feature": names[order[::-1][:k]], "weight": coef[order[::-1][:k]]}),
            pd.DataFrame({"towards": RELIABLE, "feature": names[order[:k]], "weight": coef[order[:k]]}),
        ],
        ignore_index=True,
    )


def heldout_repeats(df: pd.DataFrame, s: ClassificationSettings, seed: int, variant: str = "plain") -> pd.DataFrame:
    k = int(min(s.folds, df.groupby("group")["outlet"].nunique().min()))
    y = labels(df)
    rows = []
    for r in range(1, s.heldout_repeats + 1):
        splitter = StratifiedGroupKFold(k, shuffle=True, random_state=seed + r)
        scores, preds, probs, fold, _ = cross_validate_full(df, splitter, s.max_features, groups=df["outlet"])
        rows += [{"variant": variant, "repeat": r, "fold": str(i + 1), "macro_f1": v} for i, v in enumerate(scores)]
        ow = outlet_weighted(df["outlet"], df["group"], y, preds, probs)
        rows.append(
            {
                "variant": variant,
                "repeat": r,
                "fold": "pooled",
                "macro_f1": f1_score(y, preds, average="macro"),
                "macro_f1_fold_mean": float(np.mean(scores)),
                "auroc": ranking(y, probs, fold)["auroc"],
                "outlet_recall_mean": ow["outlet_recall_mean"],
                "outlet_recall_reliable": ow[f"outlet_recall_{RELIABLE}"],
                "outlet_recall_unreliable": ow[f"outlet_recall_{UNRELIABLE}"],
                "outlet_accuracy": ow["outlet_accuracy"],
            }
        )
    return pd.DataFrame(rows)


def repeats_summary(rep: pd.DataFrame) -> pd.DataFrame:
    """Per variant and metric: mean, sample SD and the 2.5 / 97.5 percentiles over the repeats."""
    pooled = rep[rep["fold"].astype(str) == "pooled"]
    metrics = (
        "macro_f1_fold_mean",
        "macro_f1",
        "auroc",
        "outlet_recall_mean",
        "outlet_recall_reliable",
        "outlet_recall_unreliable",
        "outlet_accuracy",
    )
    rows = []
    for variant, g in pooled.groupby("variant", sort=False):
        for m in metrics:
            if m not in g:
                continue
            x = pd.to_numeric(g[m], errors="coerce").dropna().to_numpy()
            if not len(x):
                continue
            lo, hi = np.percentile(x, [2.5, 97.5])
            rows.append(
                {
                    "variant": variant,
                    "metric": m,
                    "repeats": len(x),
                    "mean": float(x.mean()),
                    "sd": sd(x),
                    "p2_5": float(lo),
                    "p97_5": float(hi),
                }
            )
    return pd.DataFrame(rows)


def leave_one_outlet_out(df: pd.DataFrame, max_features: int) -> tuple[pd.DataFrame, dict]:
    y = labels(df)
    preds, probs = np.full(len(df), -1), np.full(len(df), np.nan)
    for train, test in LeaveOneGroupOut().split(df["text"], y, df["outlet"]):
        if len(np.unique(y[train])) < 2:
            continue
        model = make_classifier(max_features).fit(df["text"].iloc[train], y[train])
        preds[test] = model.predict(df["text"].iloc[test])
        probs[test] = model.predict_proba(df["text"].iloc[test])[:, list(model.classes_).index(1)]
    ok = preds >= 0
    per = (
        pd.DataFrame(
            {"outlet": df["outlet"][ok], "group": df["group"][ok], "correct": preds[ok] == y[ok], "prob": probs[ok]}
        )
        .groupby(["group", "outlet"])
        .agg(articles=("correct", "size"), correct=("correct", "sum"), mean_prob_unreliable=("prob", "mean"))
        .reset_index()
    )
    per["accuracy"] = per["correct"] / per["articles"]
    rank = ranking(y[ok], probs[ok], np.zeros(ok.sum(), int))
    summary = {
        "models": int(per["outlet"].nunique()),
        "pooled_macro_f1": float(f1_score(y[ok], preds[ok], average="macro")),
        **{f"mean_outlet_accuracy_{g}": float(per.loc[per["group"] == g, "accuracy"].mean()) for g in GROUPS},
        **recall_by_group(y[ok], preds[ok]),
        "auroc": rank["auroc"],
        "auprc": rank["auprc"],
        **outlet_weighted(df["outlet"][ok], df["group"][ok], y[ok], preds[ok], probs[ok]),
    }
    return per, summary


def _other_classifiers(ctx: Context, df: pd.DataFrame, design: pd.DataFrame) -> dict[str, pd.DataFrame]:
    from rona_outlets.embeddings.store import EmbeddingStore

    out = {}
    store = EmbeddingStore.of(ctx.settings)
    if store.has("articles"):
        pred = embedding_probe(df, store.article_matrix(df["article_id"]), design)
        ctx.store.write(NAME, "embedding_probe_predictions", pred)
        out["embeddings"] = pred
    for f in sorted((Path(ctx.settings.path("data")) / "transformer").glob("*/predictions.csv")):
        pred = pd.read_csv(f, dtype={"article_id": str})
        if not set(pred["article_id"]) <= set(design["article_id"]):
            log.warning("%s was made on another sample: run `rona-outlets finetune` again", f)
            continue
        out[f"transformer:{f.parent.name}"] = pred
    return out


def _sign_test(diffs: np.ndarray) -> tuple[int, int, float]:
    pos, neg = int((diffs > 0).sum()), int((diffs < 0).sum())
    p = float(stats.binomtest(pos, pos + neg, 0.5).pvalue) if pos + neg else float("nan")
    return pos, neg, p


def _wilcoxon(diffs: np.ndarray) -> float:
    d = diffs[diffs != 0]
    if len(d) < 2:
        return float("nan")
    return float(stats.wilcoxon(d).pvalue)


def _paired_row(reference: str, name: str, level: str, ref_values, other_values) -> dict:
    """Differences other minus reference over paired units, with the Wilcoxon signed-rank and the sign test."""
    r, o = np.asarray(ref_values, float), np.asarray(other_values, float)
    diffs = o - r
    pos, neg, p_sign = _sign_test(diffs)
    return {
        "reference": reference,
        "classifier": name,
        "level": level,
        "n": len(diffs),
        "reference_mean": float(r.mean()) if len(r) else np.nan,
        "other_mean": float(o.mean()) if len(o) else np.nan,
        "mean_diff": float(diffs.mean()) if len(diffs) else np.nan,
        "median_diff": float(np.median(diffs)) if len(diffs) else np.nan,
        "positive": pos,
        "negative": neg,
        "p_wilcoxon": _wilcoxon(diffs),
        "p_sign": p_sign,
    }


def paired(design: pd.DataFrame, preds: dict[str, pd.DataFrame], reference: str = "masked") -> pd.DataFrame:
    if reference not in preds:
        return pd.DataFrame()
    d = design[["article_id", "outlet", "group", "fold_outlets_held_out"]]

    def held_out(name: str) -> pd.DataFrame:
        p = preds[name]
        p = p[p["evaluation"] == "outlets_held_out"][["article_id", "prediction"]]
        x = p.merge(d, on="article_id")
        return x.assign(correct=x["prediction"].astype(int) == (x["group"] == UNRELIABLE).astype(int))

    ref = held_out(reference)
    rows = []
    for name in preds:
        if name == reference:
            continue
        other = held_out(name)
        common = set(ref["article_id"]) & set(other["article_id"])
        a = ref[ref["article_id"].isin(common)]
        b = other[other["article_id"].isin(common)]
        acc = pd.concat(
            [
                a.groupby(["group", "outlet"])["correct"].mean().rename("reference"),
                b.groupby(["group", "outlet"])["correct"].mean().rename("other"),
            ],
            axis=1,
        ).reset_index()
        for level, x in (
            ("outlets", acc),
            (f"outlets: {UNRELIABLE}", acc[acc["group"] == UNRELIABLE]),
            (f"outlets: {RELIABLE}", acc[acc["group"] == RELIABLE]),
        ):
            rows.append(_paired_row(reference, name, level, x["reference"], x["other"]))
        f1_ref, f1_other = [], []
        for f, g in a.groupby("fold_outlets_held_out"):
            h = b[b["fold_outlets_held_out"] == f].set_index("article_id").loc[g["article_id"]]
            y = (g["group"] == UNRELIABLE).astype(int).to_numpy()
            f1_ref.append(f1_score(y, g["prediction"].astype(int), average="macro"))
            f1_other.append(f1_score(y, h["prediction"].astype(int), average="macro"))
        row = _paired_row(reference, name, "folds (macro-F1)", f1_ref, f1_other)
        row["fold_diffs"] = " ".join(f"{o - r:.3f}" for r, o in zip(f1_ref, f1_other))
        rows.append(row)
    return pd.DataFrame(rows)


def _probe_accuracy(x, outlets: np.ndarray, seed: int, lexical: bool = False, max_features: int = 200_000) -> float:
    pred = np.empty(len(outlets), dtype=object)
    for train, test in StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(outlets)), outlets):
        if lexical:
            model = make_outlet_identifier(max_features).fit(x.iloc[train], outlets[train])
            pred[test] = model.predict(x.iloc[test])
        else:
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
            pred[test] = model.fit(x[train], outlets[train]).predict(x[test])
    return float(np.mean(pred == outlets))


def transformer_embeddings(folder: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {}
    parts = sorted((folder / "parts").glob("random-*-emb.npz"))
    if parts:
        z = [np.load(p, allow_pickle=False) for p in parts]
        out["fine-tuned"] = (
            np.concatenate([a["ids"] for a in z]).astype(str),
            np.concatenate([a["x"] for a in z]).astype(np.float32),
        )
    pre = folder / "parts" / "pretrained-emb.npz"
    if pre.exists():
        a = np.load(pre, allow_pickle=False)
        out["pretrained"] = (a["ids"].astype(str), a["x"].astype(np.float32))
    return out


def outlet_probe(ctx: Context, df: pd.DataFrame, s: ClassificationSettings, seed: int) -> pd.DataFrame:
    keep = df.groupby("outlet")["outlet"].transform("size") >= s.outlet_id_min_articles
    d = df[keep].reset_index(drop=True)
    majority = float(d["outlet"].value_counts(normalize=True).iloc[0])
    rows = []
    for folder in sorted((Path(ctx.settings.path("data")) / "transformer").glob("*")):
        for kind, (ids, x) in transformer_embeddings(folder).items():
            pos = pd.Series(np.arange(len(ids)), index=ids)
            sel = d[d["article_id"].isin(pos.index)]
            if len(sel) < len(d) * 0.99:
                log.warning("%s: %s representations cover %d of %d articles", folder.name, kind, len(sel), len(d))
                continue
            acc = _probe_accuracy(x[pos.loc[sel["article_id"]].to_numpy()], sel["outlet"].to_numpy(), seed)
            rows.append(
                {
                    "classifier": f"transformer:{folder.name}",
                    "representation": kind,
                    "articles": len(sel),
                    "outlets": int(sel["outlet"].nunique()),
                    "accuracy": acc,
                    "majority": majority,
                }
            )
    if rows:
        texts = variant_texts(d["text"], d["outlet"].unique(), "masked")
        acc = _probe_accuracy(texts, d["outlet"].to_numpy(), seed, lexical=True, max_features=s.max_features)
        rows.append(
            {
                "classifier": "lexical",
                "representation": "TF-IDF, outlet names masked",
                "articles": len(d),
                "outlets": int(d["outlet"].nunique()),
                "accuracy": acc,
                "majority": majority,
            }
        )
    return pd.DataFrame(rows)


def assign_outlets(sizes: pd.Series, seed: int, ratios=SPLIT_RATIOS) -> dict:
    rng = np.random.default_rng(seed)
    order = sorted(sizes.index, key=lambda o: (-sizes[o], rng.random()))
    total = sizes.sum()
    filled = dict.fromkeys(SPLITS, 0)
    assignment = {}
    if len(order) >= 3:
        for split, outlet in zip(("test", "dev"), order[::-1][:2]):
            assignment[outlet] = split
            filled[split] += sizes[outlet]
    for outlet in order:
        if outlet in assignment:
            continue
        split = max(SPLITS, key=lambda s: ratios[SPLITS.index(s)] * total - filled[s])
        assignment[outlet] = split
        filled[split] += sizes[outlet]
    return assignment


def split_assignment(articles: pd.DataFrame, released: pd.DataFrame | None, seed: int) -> dict:
    if released is not None:
        return dict(zip(released["outlet"], released["split"]))
    out = {}
    for g in (RELIABLE, UNRELIABLE):
        out.update(assign_outlets(articles.loc[articles["group"] == g, "outlet"].value_counts(), seed))
    return out


def released_split(full: pd.DataFrame, split_of: dict, s: ClassificationSettings, seed: int) -> pd.DataFrame:
    """Train on the training split (capped per outlet, groups balanced), score every article of dev and test."""
    d = full.assign(split=full["outlet"].map(split_of))
    train = balance_groups(cap_per_outlet(d[d["split"] == "train"], s.per_outlet, seed), seed)
    model = make_classifier(s.max_features).fit(train["text"], labels(train))
    rows = []
    for split in SPLITS[1:]:
        part = d[d["split"] == split]
        if part["group"].nunique() < 2:
            continue
        yt = labels(part)
        p = model.predict(part["text"])
        rows.append(
            {
                "split": split,
                "articles": len(part),
                "reliable_articles": int((yt == 0).sum()),
                "unreliable_articles": int((yt == 1).sum()),
                "reliable_outlets": part.loc[yt == 0, "outlet"].nunique(),
                "unreliable_outlets": part.loc[yt == 1, "outlet"].nunique(),
                "correct_reliable": int(((p == 0) & (yt == 0)).sum()),
                "correct_unreliable": int(((p == 1) & (yt == 1)).sum()),
                "macro_f1": f1_score(yt, p, average="macro"),
                "accuracy": accuracy_score(yt, p),
                **recall_by_group(yt, p),
            }
        )
    return pd.DataFrame(rows)


def fold_design(df: pd.DataFrame, s: ClassificationSettings, seed: int) -> pd.DataFrame:
    y = labels(df)
    out = df[["article_id", "outlet", "group"]].copy()
    out["fold_random"] = -1
    out["fold_outlets_held_out"] = -1
    for i, (_, test) in enumerate(StratifiedKFold(s.folds, shuffle=True, random_state=seed).split(df, y)):
        out.iloc[test, out.columns.get_loc("fold_random")] = i
    k = int(min(s.folds, df.groupby("group")["outlet"].nunique().min()))
    for i, (_, test) in enumerate(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(df, y, df["outlet"])):
        out.iloc[test, out.columns.get_loc("fold_outlets_held_out")] = i
    return out


def score_predictions(design: pd.DataFrame, pred: pd.DataFrame) -> list[dict]:
    rows = []
    for evaluation in ("random", "outlets_held_out"):
        p = pred[pred["evaluation"] == evaluation]
        p = p.drop(columns=[c for c in ("fold", "label", "outlet", "group") if c in p.columns]).merge(
            design, on="article_id"
        )
        if not len(p):
            continue
        y = (p["group"] == UNRELIABLE).astype(int).to_numpy()
        yhat = p["prediction"].astype(int).to_numpy()
        prob = p["prob_unreliable"].astype(float).to_numpy() if "prob_unreliable" in p else np.full(len(p), np.nan)
        fold = p[f"fold_{evaluation}"].to_numpy()
        folds = [f1_score(y[fold == f], yhat[fold == f], average="macro") for f in sorted(np.unique(fold))]
        row = {
            "evaluation": evaluation,
            "folds": len(folds),
            "macro_f1_mean": float(np.mean(folds)),
            "macro_f1_sd": sd(folds),
            "macro_f1_pooled": float(f1_score(y, yhat, average="macro")),
            **ranking(y, prob, fold),
        }
        if evaluation != "random":
            row.update(recall_by_group(y, yhat))
            row.update(outlet_weighted(p["outlet"], p["group"], y, yhat, prob))
        rows.append(row)
    return rows


def embedding_probe(df: pd.DataFrame, x: np.ndarray, design: pd.DataFrame) -> pd.DataFrame:
    y = labels(df)
    rows = []
    for evaluation in ("random", "outlets_held_out"):
        fold = design[f"fold_{evaluation}"].to_numpy()
        for f in np.unique(fold):
            train, test = fold != f, fold == f
            if len(np.unique(y[train])) < 2:
                continue
            model = LogisticRegression(max_iter=2000, C=1.0).fit(x[train], y[train])
            rows.append(
                pd.DataFrame(
                    {
                        "article_id": df["article_id"].to_numpy()[test],
                        "evaluation": evaluation,
                        "fold": f,
                        "prediction": model.predict(x[test]),
                        "prob_unreliable": np.round(model.predict_proba(x[test])[:, list(model.classes_).index(1)], 5),
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def prepare(articles: pd.DataFrame, s: ClassificationSettings, seed: int) -> pd.DataFrame:
    df = articles[["article_id", "outlet", "group"]].assign(text=probe_texts(articles))
    df = cap_per_outlet(df, s.per_outlet, seed)
    return balance_groups(df, seed).sample(frac=1, random_state=seed).reset_index(drop=True)


def run(ctx: Context) -> dict:
    s, seed, store = ctx.settings.classification, ctx.seed, ctx.store
    articles = ctx.data.articles()
    df = prepare(articles, s, seed)
    if df["group"].nunique() < 2 or df.groupby("group")["outlet"].nunique().min() < 2 or len(df) < 50:
        return {"skipped": "needs both groups, >= 2 outlets per group and >= 50 articles"}
    design = fold_design(df, s, seed)
    store.write(NAME, "fold_design", design)
    summary, folds, per_outlet, confusion, preds = [], [], [], [], {}
    plain = None
    for variant in s.variants:
        data = df.assign(text=variant_texts(df["text"], df["outlet"].unique(), variant))
        r = evaluate(data, s, seed, variant, identify=True)
        plain = r if variant == "plain" else plain
        preds[variant] = r.predictions
        summary += [{"variant": variant, **row} for row in score_predictions(design, r.predictions)]
        folds.append(r.folds.assign(variant=variant))
        per_outlet.append(r.per_outlet.assign(variant=variant))
        confusion.append(r.confusion.assign(variant=variant))
        store.write_json(NAME, f"outlet_identification_{variant}", r.identification)
        if r.top_features is not None:
            store.write(NAME, f"top_features_{variant}", r.top_features)
    store.write(
        NAME, "lexical_predictions", pd.concat([p.assign(variant=v) for v, p in preds.items()], ignore_index=True)
    )
    for name, pred in _other_classifiers(ctx, df, design).items():
        preds[name] = pred
        summary += [{"variant": name, **row} for row in score_predictions(design, pred)]
    store.write(NAME, "summary", pd.DataFrame(summary))
    store.write(NAME, "heldout_folds", pd.concat(folds, ignore_index=True))
    store.write(NAME, "heldout_per_outlet", pd.concat(per_outlet, ignore_index=True))
    store.write(NAME, "heldout_confusion", pd.concat(confusion, ignore_index=True))
    if "masked" in preds and len(preds) > 1:
        store.write(NAME, "paired", paired(design, preds, "masked"))
    probe = outlet_probe(ctx, df, s, seed)
    if len(probe):
        store.write(NAME, "outlet_probe", probe)
    store.write_json(
        NAME,
        "sample",
        {
            "articles": len(df),
            "per_outlet_cap": s.per_outlet,
            **{f"outlets_{g}": int(df.loc[df["group"] == g, "outlet"].nunique()) for g in GROUPS},
            **{f"articles_{g}": int((df["group"] == g).sum()) for g in GROUPS},
        },
    )
    out = {"articles": len(df)}
    if plain is not None:
        out.update(A=round(float(plain.random_scores.mean()), 3), B=round(float(plain.heldout_scores.mean()), 3))
    if s.heldout_repeats:
        reps = []
        for variant in [v for v in REPEAT_VARIANTS if v in s.variants] or ["plain"]:
            data = df.assign(text=variant_texts(df["text"], df["outlet"].unique(), variant))
            reps.append(heldout_repeats(data, s, seed, variant))
        rep = pd.concat(reps, ignore_index=True)
        store.write(NAME, "heldout_repeats", rep)
        store.write(NAME, "heldout_repeats_summary", repeats_summary(rep))
    if s.leave_one_outlet_out:
        per, loo = leave_one_outlet_out(df, s.max_features)
        store.write(NAME, "loo_per_outlet", per)
        store.write_json(NAME, "loo_summary", loo)
        out["loo_pooled_macro_f1"] = round(loo["pooled_macro_f1"], 3)
    if s.released_split:
        full = articles[["article_id", "outlet", "group"]].assign(text=probe_texts(articles))
        released = ctx.data.splits() if ctx.data.has(S.SPLITS) else None
        split_of = split_assignment(full, released, seed)
        store.write(
            NAME,
            "split_assignment",
            pd.DataFrame(sorted(split_of.items()), columns=["outlet", "split"]).assign(
                source="released file" if released is not None else "recomputed"
            ),
        )
        rs = released_split(full, split_of, s, seed)
        store.write(NAME, "released_split", rs)
    return out
