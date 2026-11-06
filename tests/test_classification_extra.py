"""RQ1 additions of the revision (referee report of 24 Oct 2026, concern 8): ranking metrics, outlet-weighted scores,
repeated grouped cross-validation, paired comparisons, equal inputs and the outlet probe."""

import numpy as np
import pandas as pd
import pytest

from rona_outlets.analyses import classification as C
from rona_outlets.config import ClassificationSettings


def _frame(n_outlets=8, per=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_outlets):
        group = "unreliable" if i % 2 else "reliable"
        cue = ["fals", "socant"] if group == "unreliable" else ["oficial", "declarat"]
        for j in range(per):
            words = list(rng.choice(["azi", "ieri", "lume", "stiri", "guvern"], 12)) + [cue[j % 2], f"site{i}"]
            rows.append({"article_id": f"o{i}-{j}", "outlet": f"o{i}.ro", "group": group, "text": " ".join(words)})
    return pd.DataFrame(rows).sample(frac=1, random_state=1).reset_index(drop=True)


def test_lead_variant_keeps_the_title_and_the_first_words():
    text = "Titlu scurt\n" + " ".join(f"w{i}" for i in range(500))
    out = C.lead_text(text)
    title, body = out.split("\n")
    assert title == "Titlu scurt" and len(body.split()) == C.LEAD_WORDS and body.split()[-1] == "w299"
    v = C.variant_texts(pd.Series([text]), ["hotnews.ro"], "masked_lead")
    assert len(v.iloc[0].split("\n")[1].split()) == C.LEAD_WORDS


def test_ranking_pooled_and_per_fold():
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    prob = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.4, 0.6, 0.7])
    fold = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    r = C.ranking(y, prob, fold)
    assert r["auroc_mean"] == pytest.approx((1.0 + 0.75) / 2)  # fold 1: 3 of 4 pairs ordered
    assert 0.5 < r["auroc"] < 1 and 0 < r["auprc"] <= 1
    assert np.isnan(C.ranking(np.zeros(4, int), np.ones(4) / 2, np.zeros(4))["auroc"])


def test_outlet_weighted_gives_every_outlet_one_vote():
    outlet = np.array(["a"] * 8 + ["b"] * 2 + ["c"] * 4)
    group = np.array(["unreliable"] * 10 + ["reliable"] * 4)
    y = (group == "unreliable").astype(int)
    pred = np.array([1] * 8 + [0, 0] + [0, 0, 0, 1])
    prob = np.array([0.9] * 8 + [0.2, 0.3] + [0.1, 0.2, 0.3, 0.6])
    r = C.outlet_weighted(outlet, group, y, pred, prob)
    assert r["outlet_recall_unreliable"] == pytest.approx((1.0 + 0.0) / 2)  # not 8 / 10
    assert r["outlet_recall_reliable"] == pytest.approx(0.75)
    assert r["outlet_accuracy_unreliable"] == 0.5 and r["outlet_accuracy_reliable"] == 1.0
    assert r["outlet_accuracy"] == pytest.approx(2 / 3)


def test_scores_paired_comparison_and_repeats():
    df = _frame()
    s = ClassificationSettings(folds=4, max_features=1000, heldout_repeats=2, top_features=0)
    design = C.fold_design(df, s, 13)
    r = C.evaluate(df, s, 13, "plain", identify=False)
    assert set(r.predictions["evaluation"]) == {"random", "outlets_held_out"}
    assert r.predictions["prob_unreliable"].between(0, 1).all()
    rows = {row["evaluation"]: row for row in C.score_predictions(design, r.predictions)}
    b = rows["outlets_held_out"]
    assert b["macro_f1_mean"] == pytest.approx(r.heldout_scores.mean())
    assert b["macro_f1_sd"] == pytest.approx(np.std(r.heldout_scores, ddof=1))
    assert {"auroc", "auprc", "outlet_recall_reliable", "outlet_accuracy"} <= set(b)
    assert "outlet_accuracy" not in rows["random"] and "auroc" in rows["random"]
    other = r.predictions.assign(prediction=1 - r.predictions["prediction"])  # a worse classifier
    p = C.paired(design, {"masked": r.predictions, "flipped": other}, "masked")
    outlets = p[p["level"] == "outlets"].iloc[0]
    assert outlets["n"] == df["outlet"].nunique() and outlets["mean_diff"] < 0
    assert set(p["level"]) >= {"outlets", "folds (macro-F1)"}
    rep = C.heldout_repeats(df, s, 13, "masked")
    summ = C.repeats_summary(rep)
    m = summ[summ["metric"] == "auroc"].iloc[0]
    assert m["repeats"] == 2 and m["p2_5"] <= m["mean"] <= m["p97_5"]


def test_outlet_probe_reads_saved_representations(tmp_path):
    folder = tmp_path / "bert"
    (folder / "parts").mkdir(parents=True)
    ids = np.array([f"x{i}" for i in range(6)])
    np.savez_compressed(folder / "parts" / "random-0-emb.npz", ids=ids[:3], x=np.ones((3, 4), np.float16))
    np.savez_compressed(folder / "parts" / "random-1-emb.npz", ids=ids[3:], x=np.zeros((3, 4), np.float16))
    np.savez_compressed(folder / "parts" / "pretrained-emb.npz", ids=ids, x=np.ones((6, 4), np.float16))
    e = C.transformer_embeddings(folder)
    assert list(e["fine-tuned"][0]) == list(ids) and e["fine-tuned"][1].shape == (6, 4)
    assert e["pretrained"][1].dtype == np.float32


def test_tiny_model_returns_representations(tmp_path):
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from rona_outlets.config import TransformerSettings
    from rona_outlets.finetune import pretrained_embeddings, train_predict

    words = ["bun", "rau", "azi", "ieri"]
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]
    (tmp_path / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    transformers.BertTokenizer(str(tmp_path / "vocab.txt")).save_pretrained(tmp_path)
    config = transformers.BertConfig(vocab_size=len(vocab), hidden_size=8, num_hidden_layers=1,
                                     num_attention_heads=2, intermediate_size=16, max_position_embeddings=16,
                                     num_labels=2)  # fmt: skip
    transformers.BertForSequenceClassification(config).save_pretrained(tmp_path)
    cfg = TransformerSettings(epochs=1, batch_size=4, max_length=8, early_stopping=False)
    train = ["bun azi"] * 4 + ["rau ieri"] * 4
    out = train_predict(str(tmp_path), train, np.array([0] * 4 + [1] * 4), ["bun", "rau ieri azi"], cfg, 13, "cpu",
                        embed_test=True)  # fmt: skip
    assert len(out) == 4 and out[3].shape == (2, 8) and out[3].dtype == np.float16
    assert len(train_predict(str(tmp_path), train, np.array([0] * 4 + [1] * 4), ["bun"], cfg, 13, "cpu")) == 3
    x = pretrained_embeddings(str(tmp_path), ["bun azi", "rau"], cfg, "cpu")
    assert x.shape == (2, 8)
