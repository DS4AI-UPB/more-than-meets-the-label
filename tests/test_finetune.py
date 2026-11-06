"""Fine-tuning with early stopping (finetune.py): the validation split, the procedure check, and a tiny model."""

import json

import numpy as np
import pytest

from rona_outlets.config import TransformerSettings
from rona_outlets.finetune import check_procedure, procedure, train_predict, validation_split


def _design():
    outlets = np.array([f"r{i}" for i in range(6) for _ in range(10)] + [f"u{i}" for i in range(4) for _ in range(10)])
    y = np.array([0] * 60 + [1] * 40)
    return outlets, y


def test_outlets_held_out_validation_takes_whole_outlets_of_each_group():
    outlets, y = _design()
    train = np.flatnonzero(~np.isin(outlets, ["r5", "u3"]))  # the test fold holds out r5 and u3
    fit, val = validation_split("outlets_held_out", train, y, outlets, 0.2, seed=13)
    assert set(fit) | set(val) == set(train) and not set(fit) & set(val)
    assert not set(outlets[fit]) & set(outlets[val])  # no outlet on both sides
    assert set(y[val]) == {0, 1} and set(y[fit]) == {0, 1}  # both groups validated, both still trained on
    assert {"r5", "u3"}.isdisjoint(set(outlets[val]))


def test_random_validation_is_stratified_and_reproducible():
    outlets, y = _design()
    train = np.arange(len(y))
    fit, val = validation_split("random", train, y, outlets, 0.1, seed=13)
    assert len(val) == 10 and (y[val] == 1).sum() == 4
    assert np.array_equal(val, validation_split("random", train, y, outlets, 0.1, seed=13)[1])


def test_folds_of_another_procedure_are_not_mixed(tmp_path):
    folder = tmp_path / "bert"
    (folder / "parts").mkdir(parents=True)
    cfg = TransformerSettings()
    check_procedure(folder, "m", cfg)  # empty folder: the procedure is recorded
    assert json.loads((folder / "training.json").read_text())["procedure"] == procedure(cfg)
    (folder / "parts" / "random-0.csv").write_text("article_id\n1\n")
    check_procedure(folder, "m", cfg)  # same procedure: fine
    with pytest.raises(RuntimeError, match="another procedure"):
        check_procedure(folder, "m", TransformerSettings(early_stopping=False))
    (folder / "training.json").unlink()  # folds from before training.json (the first full run)
    with pytest.raises(RuntimeError, match="Move the folder aside"):
        check_procedure(folder, "m", cfg)


def test_tiny_model_stops_early_and_predicts(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    words = ["bun", "frumos", "corect", "rau", "urat", "fals", "azi", "ieri", "stiri", "lume"]
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]
    (tmp_path / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    tok = transformers.BertTokenizer(str(tmp_path / "vocab.txt"), do_lower_case=True)
    torch.manual_seed(0)
    config = transformers.BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                                     num_attention_heads=2, intermediate_size=32, max_position_embeddings=32,
                                     num_labels=2)  # fmt: skip
    transformers.BertForSequenceClassification(config).save_pretrained(tmp_path)
    tok.save_pretrained(tmp_path)
    rng = np.random.default_rng(0)

    def texts(n, label):
        pool = words[3:6] if label else words[:3]
        return [" ".join(rng.choice(pool + words[6:], 6)) for _ in range(n)]

    train = texts(40, 0) + texts(40, 1)
    train_y = np.array([0] * 40 + [1] * 40)
    val = texts(10, 0) + texts(10, 1)
    val_y = np.array([0] * 10 + [1] * 10)
    cfg = TransformerSettings(epochs=20, learning_rate=5e-3, batch_size=8, max_length=16, warmup=0.0, patience=2,
                              evals_per_epoch=1)  # fmt: skip
    pred, prob, record = train_predict(str(tmp_path), train, train_y, texts(5, 0) + texts(5, 1), cfg, 13, "cpu",
                                       val_texts=val, val_y=val_y)  # fmt: skip
    assert len(pred) == 10 and ((prob >= 0) & (prob <= 1)).all()
    assert record["early_stopping"] and record["curve"] and record["validation_articles"] == 20
    best = min(loss for _, loss in record["curve"])
    assert record["best_validation_loss"] == best
    assert record["best_step"] <= record["stopped_step"] <= record["max_steps"]
    if record["stopped_step"] < record["max_steps"]:  # it stopped: the last `patience` checks did not improve
        assert all(loss >= best for _, loss in record["curve"][-cfg.patience :])
    fixed = train_predict(str(tmp_path), train, train_y, val, TransformerSettings(epochs=1, batch_size=8,
                          max_length=16, early_stopping=False), 13, "cpu")[2]  # fmt: skip
    assert not fixed["early_stopping"] and fixed["best_step"] == fixed["stopped_step"] == fixed["max_steps"]
    # passes without gradients go longest first; predictions and vectors come back in the order of the texts
    from rona_outlets.finetune import pretrained_embeddings

    test = [" ".join(words[: 2 + i % 7]) for i in range(11)]
    runs = [train_predict(str(tmp_path), train, train_y, test, TransformerSettings(epochs=1, batch_size=8,
            max_length=16, early_stopping=False, eval_batch_size=b), 13, "cpu", embed_test=True)
            for b in (1, 4)]  # fmt: skip
    assert np.allclose(runs[0][1], runs[1][1], atol=1e-5) and np.allclose(runs[0][3], runs[1][3], atol=1e-2)
    one, many = (pretrained_embeddings(str(tmp_path), test, TransformerSettings(max_length=16, eval_batch_size=b),
                                       "cpu") for b in (1, 4))  # fmt: skip
    assert one.shape == (11, 16) and np.allclose(one, many, atol=1e-2)
