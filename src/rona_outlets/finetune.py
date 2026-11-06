"""``rona-outlets finetune``: fine-tuned transformer classifiers for RQ1."""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from rona_outlets.analyses import classification as C
from rona_outlets.config import Settings, TransformerSettings
from rona_outlets.data.loaders import analytic_data
from rona_outlets.utils.io import atomic_write_json, read_json
from rona_outlets.utils.provenance import stamp

log = logging.getLogger("rona_outlets")
EVALUATIONS = ("random", "outlets_held_out")


def slug(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", model_id.split("/")[-1]).strip("-")


def _amp_dtype(precision: str, device: str, torch):
    if device != "cuda" or precision == "float32":
        return None
    if precision == "auto":
        precision = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    return {"float16": torch.float16, "bfloat16": torch.bfloat16}[precision]


PROCEDURE_KEYS = (
    "variant",
    "epochs",
    "learning_rate",
    "batch_size",
    "max_length",
    "warmup",
    "early_stopping",
    "validation",
    "evals_per_epoch",
    "patience",
)


def by_length(texts: list[str], size: int) -> list[np.ndarray]:
    order = np.argsort([-len(t) for t in texts], kind="stable")
    return [order[i : i + size] for i in range(0, len(order), size)]


def procedure(cfg: TransformerSettings) -> dict:
    return {k: getattr(cfg, k) for k in PROCEDURE_KEYS}


def sample_digest(df: pd.DataFrame, design: pd.DataFrame) -> str:
    import hashlib

    d = design.sort_values("article_id", kind="stable")
    text = "\n".join(f"{a},{r},{h}" for a, r, h in zip(d["article_id"], d["fold_random"], d["fold_outlets_held_out"]))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def check_procedure(folder: Path, model_id: str, cfg: TransformerSettings, sample: str | None = None) -> None:
    want = {"model": model_id, "procedure": procedure(cfg), **({"sample": sample} if sample else {})}
    have = read_json(folder / "training.json")
    done = sorted((folder / "parts").glob("*.csv"))
    if done and have != want:
        was = (have or {}).get("procedure", "fixed epochs, before training.json (October 2026)")
        why = (
            "on another sample"
            if have and have.get("procedure") == want["procedure"]
            else f"with another procedure ({was})"
        )
        raise RuntimeError(
            f"{folder} holds {len(done)} fold(s) trained {why}. Move the folder aside "
            f"(e.g. to {folder.parent.parent / 'transformer-earlier' / folder.name}) and run again"
        )
    atomic_write_json(folder / "training.json", want)


def validation_split(
    evaluation: str, train: np.ndarray, y: np.ndarray, outlets: np.ndarray, share: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """(fit, validation) positions within `train`."""
    rng = np.random.default_rng(seed)
    val = []
    for label in np.unique(y[train]):
        members = train[y[train] == label]
        if evaluation == "outlets_held_out":
            names = np.unique(outlets[members])
            if len(names) < 2:
                continue
            k = min(max(1, round(share * len(names))), len(names) - 1)
            chosen = rng.choice(names, size=k, replace=False)
            val.append(members[np.isin(outlets[members], chosen)])
        else:
            k = int(round(share * len(members)))
            val.append(rng.choice(members, size=k, replace=False))
    v = np.sort(np.concatenate(val)) if val else np.array([], dtype=int)
    return np.setdiff1d(train, v), v


def train_predict(
    model_id: str,
    train_texts: list[str],
    train_y: np.ndarray,
    test_texts: list[str],
    cfg: TransformerSettings,
    seed: int,
    device: str | None = None,
    val_texts: list[str] | None = None,
    val_y: np.ndarray | None = None,
    embed_test: bool = False,
):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=2).to(device)
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    amp = _amp_dtype(cfg.precision, device, torch)
    scaler = torch.amp.GradScaler("cuda", enabled=amp == torch.float16)
    micro = cfg.micro_batch_size or cfg.batch_size
    log.info(
        "%s on %s: batch %d in passes of %d, %s",
        model_id,
        device,
        cfg.batch_size,
        micro,
        str(amp or torch.float32).removeprefix("torch."),
    )

    def encode(texts: list[str], idx: np.ndarray) -> dict:
        enc = tok(
            [texts[j] for j in idx], truncation=True, max_length=cfg.max_length, padding=True, return_tensors="pt"
        )
        return {k: v.to(device) for k, v in enc.items()}

    def autocast():
        return torch.autocast(device_type="cuda", dtype=amp or torch.float32, enabled=amp is not None)

    per_epoch = math.ceil(len(train_texts) / cfg.batch_size)
    steps = cfg.epochs * per_epoch
    warm = int(cfg.warmup * steps)
    stopping = bool(cfg.early_stopping and val_texts)
    every = max(1, math.ceil(per_epoch / max(cfg.evals_per_epoch, 1)))
    record: dict = {"max_steps": steps, "steps_per_epoch": per_epoch, "early_stopping": stopping, "curve": []}
    best_loss, best_state, best_step, waiting = math.inf, None, steps, 0
    val_batches = by_length(val_texts or [], cfg.eval_batch_size)

    def validation_loss(net) -> float:
        net.eval()
        total, n = 0.0, len(val_texts)
        with torch.no_grad():
            for idx in val_batches:
                with autocast():
                    logits = net(**encode(val_texts, idx)).logits.float()
                total += torch.nn.functional.cross_entropy(
                    logits, torch.as_tensor(val_y[idx], dtype=torch.long, device=device), reduction="sum"
                ).item()
        net.train()
        return total / max(n, 1)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm else max(0.0, (steps - s) / max(steps - warm, 1))
    )
    labels = torch.tensor(train_y, dtype=torch.long)
    rng = np.random.default_rng(seed)
    model.train()
    step = 0
    stop = False
    for epoch in range(cfg.epochs):
        if stop:
            break
        order = rng.permutation(len(train_texts))
        for i in range(0, len(order), cfg.batch_size):
            batch = order[i : i + cfg.batch_size]
            total = 0.0
            for j in range(0, len(batch), micro):
                idx = batch[j : j + micro]
                with autocast():
                    loss = model(**encode(train_texts, idx), labels=labels[idx].to(device)).loss
                loss = loss * (len(idx) / len(batch))
                scaler.scale(loss).backward()
                total += loss.item()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 200 == 0:
                log.info("epoch %d, step %d/%d, loss %.4f", epoch + 1, step, steps, total)
            if stopping and (step % every == 0 or step == steps):
                loss_v = validation_loss(model)
                record["curve"].append([step, round(loss_v, 5)])
                if loss_v < best_loss:
                    best_loss, best_step, waiting = loss_v, step, 0
                    best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
                else:
                    waiting += 1
                log.info(
                    "epoch %d, step %d/%d: validation loss %.4f (best %.4f at step %d)",
                    epoch + 1,
                    step,
                    steps,
                    loss_v,
                    best_loss,
                    best_step,
                )
                if waiting >= cfg.patience:
                    log.info("early stop at step %d: the checkpoint of step %d predicts", step, best_step)
                    stop = True
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    record.update(
        {
            "stopped_step": step,
            "best_step": best_step if stopping else step,
            "best_epoch": round((best_step if stopping else step) / per_epoch, 2),
            "best_validation_loss": None if best_loss == math.inf else round(best_loss, 5),
            "train_articles": len(train_texts),
            "validation_articles": len(val_texts or []),
        }
    )
    model.eval()
    probs = np.empty(len(test_texts))
    vectors = []
    with torch.no_grad():
        for idx in by_length(test_texts, cfg.eval_batch_size):
            enc = encode(test_texts, idx)
            with autocast():
                out = model(**enc, output_hidden_states=embed_test)
            probs[idx] = torch.softmax(out.logits.float(), dim=-1)[:, 1].cpu().numpy()
            if embed_test:
                vectors.append((idx, _mean_pool(out.hidden_states[-1], enc["attention_mask"])))
    del model, opt, best_state
    if device == "cuda":
        torch.cuda.empty_cache()
    if embed_test:
        return (probs >= 0.5).astype(int), probs, record, _in_order(vectors, len(test_texts))
    return (probs >= 0.5).astype(int), probs, record


def _in_order(vectors: list[tuple[np.ndarray, np.ndarray]], n: int) -> np.ndarray:
    out = np.empty((n, vectors[0][1].shape[1]), dtype=np.float16)
    for idx, v in vectors:
        out[idx] = v
    return out


def _mean_pool(hidden, mask) -> np.ndarray:
    m = mask.unsqueeze(-1).to(hidden.dtype)
    return ((hidden * m).sum(1) / m.sum(1).clamp(min=1)).float().cpu().numpy()


def pretrained_embeddings(model_id: str, texts: list[str], cfg: TransformerSettings, device: str | None = None):
    """Mean-pooled last-layer representations of `texts` by the pretrained model, before any fine-tuning (float16)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device).eval()
    amp = _amp_dtype(cfg.precision, device, torch)
    vectors = []
    with torch.no_grad():
        for idx in by_length(texts, cfg.eval_batch_size):
            enc = tok(
                [texts[j] for j in idx], truncation=True, max_length=cfg.max_length, padding=True, return_tensors="pt"
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.autocast(device_type="cuda", dtype=amp or torch.float32, enabled=amp is not None):
                hidden = model(**enc).last_hidden_state
            vectors.append((idx, _mean_pool(hidden, enc["attention_mask"])))
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return _in_order(vectors, len(texts))


def run(
    settings: Settings,
    models: list[str] | None = None,
    evaluations: tuple[str, ...] = EVALUATIONS,
    device: str | None = None,
) -> dict[str, Path]:
    s, t, seed = settings.classification, settings.transformer, settings.seed
    data = analytic_data(settings)
    df = C.prepare(data.articles(), s, seed)
    design = C.fold_design(df, s, seed)
    texts = C.variant_texts(df["text"], df["outlet"].unique(), t.variant).tolist()
    y = C.labels(df)
    outlets = df["outlet"].to_numpy()
    out = {}
    for model_id in models or list(t.models):
        folder = Path(settings.path("data")) / "transformer" / slug(model_id)
        parts = folder / "parts"
        parts.mkdir(parents=True, exist_ok=True)
        check_procedure(folder, model_id, t, sample_digest(df, design))
        for e, evaluation in enumerate(evaluations):
            fold = design[f"fold_{evaluation}"].to_numpy()
            for f in np.unique(fold):
                part = parts / f"{evaluation}-{f}.csv"
                if part.exists():
                    continue
                train, test = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
                val = np.array([], dtype=int)
                if t.early_stopping:
                    train, val = validation_split(evaluation, train, y, outlets, t.validation, seed * 100 + 10 * e + f)
                log.info(
                    "%s: %s fold %d (%d training, %d validation, %d test articles)",
                    model_id,
                    evaluation,
                    f,
                    len(train),
                    len(val),
                    len(test),
                )
                embed = bool(t.probe_outlets and evaluation == "random")
                result = train_predict(
                    model_id,
                    [texts[i] for i in train],
                    y[train],
                    [texts[i] for i in test],
                    t,
                    seed,
                    device,
                    val_texts=[texts[i] for i in val],
                    val_y=y[val],
                    embed_test=embed,
                )
                pred, prob, record = result[:3]
                if embed:
                    np.savez_compressed(
                        parts / f"{evaluation}-{f}-emb.npz",
                        ids=df["article_id"].to_numpy()[test].astype(str),
                        x=result[3],
                    )
                record["validation_outlets"] = sorted(set(outlets[val])) if evaluation == "outlets_held_out" else []
                atomic_write_json(parts / f"{evaluation}-{f}.json", record)
                pd.DataFrame(
                    {
                        "article_id": df["article_id"].to_numpy()[test],
                        "evaluation": evaluation,
                        "fold": f,
                        "label": y[test],
                        "prediction": pred,
                        "prob_unreliable": np.round(prob, 5),
                    }
                ).to_csv(part, index=False)
        if t.probe_outlets:
            missing = [p.stem for p in sorted(parts.glob("random-*.csv")) if not (parts / f"{p.stem}-emb.npz").exists()]
            if missing:
                log.warning(
                    "%s: no representations for %s (folds trained before probe_outlets): the outlet probe "
                    "needs a new run of this model",
                    model_id,
                    ", ".join(missing),
                )
            pre = parts / "pretrained-emb.npz"
            if not pre.exists():
                log.info("%s: representations of the %d articles before fine-tuning", model_id, len(texts))
                x = pretrained_embeddings(model_id, texts, t, device)
                np.savez_compressed(pre, ids=df["article_id"].to_numpy().astype(str), x=x)
        frames = [pd.read_csv(p, dtype={"article_id": str}) for p in sorted(parts.glob("*.csv"))]
        pd.concat(frames, ignore_index=True).to_csv(folder / "predictions.csv", index=False)
        records = [read_json(p) or {} for p in sorted(parts.glob("*.json"))]
        best = [r["best_epoch"] for r in records if r.get("best_epoch") is not None]
        atomic_write_json(
            folder / "meta.json",
            {
                "model": model_id,
                "settings": {k: getattr(t, k) for k in t.__dataclass_fields__ if k != "models"},
                "sample": len(df),
                "evaluations": list(evaluations),
                "procedure": procedure(t),
                "best_epoch": {"median": float(np.median(best)), "min": min(best), "max": max(best)} if best else None,
                **stamp("updated"),
            },
        )
        out[model_id] = folder / "predictions.csv"
        log.info("%s -> %s", model_id, folder / "predictions.csv")
    return out
