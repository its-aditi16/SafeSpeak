"""PHASE 4: fine-tune BETO (dccuchile/bert-base-spanish-wwm-cased).

    python -m models.train_beto                       # task = hate, defaults from utils/config.py
    python -m models.train_beto --epochs 4 --lr 2e-5
    python -m models.train_beto --smoke               # 200-example run to check the pipeline

* Pretrained BETO weights + a freshly initialised classification head
  (no training from scratch).
* Train on TRAIN, early-stop / select checkpoint on DEV macro-F1,
  evaluate once on the held-out TEST split.
* Uses CUDA if available, otherwise CPU.
* Saves model + tokenizer to saved_models/beto_<task>/.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.metrics import compute_metrics  # noqa: E402
from preprocessing.clean_text import clean_for_beto  # noqa: E402
from utils import config  # noqa: E402
from utils.helpers import get_splits, save_json  # noqa: E402

CHECKPOINT_DIR = Path.home() / ".cache" / "safespeak" / "checkpoints"  # outside OneDrive / repo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="hate", choices=list(config.TASKS))
    ap.add_argument("--epochs", type=float, default=config.BETO_EPOCHS)
    ap.add_argument("--lr", type=float, default=config.BETO_LR)
    ap.add_argument("--batch-size", type=int, default=config.BETO_BATCH_SIZE)
    ap.add_argument("--max-length", type=int, default=0, help="0 = derive from train token lengths (p99, <=128)")
    ap.add_argument("--patience", type=int, default=1, help="early-stopping patience in evaluations (epochs)")
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4),
                    help="CPU threads (8 was fastest on a 10-core hybrid laptop CPU; benchmark yours)")
    ap.add_argument("--finalize-from-checkpoints", action="store_true",
                    help="skip training: load the best epoch checkpoint (by dev macro-F1) of an interrupted run "
                         "and run the normal dev/test evaluation + save (used to stop after fewer epochs)")
    ap.add_argument("--smoke", action="store_true", help="tiny run to test the pipeline (not saved as final model)")
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(config.RANDOM_SEED)
    if not torch.cuda.is_available():
        torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    task = args.task
    classes = config.TASKS[task]["classes"]
    label2id = {c: i for i, c in enumerate(classes)}
    id2label = {i: c for c, i in label2id.items()}

    splits = get_splits(task)
    if args.smoke:
        splits = {k: v.sample(min(len(v), 200 if k == "train" else 100), random_state=0) for k, v in splits.items()}
    print(f"[{task}] device={device} threads={torch.get_num_threads()} "
          f"train={len(splits['train'])} dev={len(splits['dev'])} test={len(splits['test'])}")

    tokenizer = AutoTokenizer.from_pretrained(config.BETO_PRETRAINED)

    def to_ds(df: pd.DataFrame) -> Dataset:
        return Dataset.from_dict({
            "text": [clean_for_beto(t) for t in df["text"]],
            "label": [label2id[l] for l in df["label"]],
        })

    ds = {k: to_ds(v) for k, v in splits.items()}

    # ---- sequence length from the TRAIN distribution only ----
    lengths = [len(tokenizer(t)["input_ids"]) for t in ds["train"]["text"]]
    p99 = int(np.percentile(lengths, 99))
    max_len = args.max_length or int(min(128, max(32, p99)))
    truncated = float(np.mean(np.array(lengths) > max_len))
    print(f"token length train: mean={np.mean(lengths):.1f} p95={np.percentile(lengths, 95):.0f} "
          f"p99={p99} max={max(lengths)} -> max_length={max_len} (truncates {truncated:.2%})")

    def tok(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_len)

    ds = {k: v.map(tok, batched=True, remove_columns=["text"]) for k, v in ds.items()}

    model = AutoModelForSequenceClassification.from_pretrained(
        config.BETO_PRETRAINED, num_labels=len(classes), id2label=id2label, label2id=label2id
    )

    def hf_metrics(eval_pred):
        logits, labels = eval_pred
        preds = logits.argmax(-1)
        m = compute_metrics([id2label[i] for i in labels], [id2label[i] for i in preds], classes)
        return {"f1_macro": m["f1_macro"], "accuracy": m["accuracy"], "f1_weighted": m["f1_weighted"]}

    run_dir = CHECKPOINT_DIR / f"beto_{task}{'_smoke' if args.smoke else ''}"
    import inspect

    supported = inspect.signature(TrainingArguments.__init__).parameters
    targ_kwargs = dict(
        output_dir=str(run_dir),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=64,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_steps=25,
        report_to=[],
        seed=config.RANDOM_SEED,
        dataloader_num_workers=0,
        use_cpu=(device == "cpu"),
    )
    # 10% linear warm-up and length-grouped batches (fewer pad tokens -> much faster on CPU);
    # argument names differ between transformers 4.x and 5.x.
    if "warmup_ratio" in supported:
        targ_kwargs["warmup_ratio"] = 0.1
    else:
        targ_kwargs["warmup_steps"] = 0.1
    if "group_by_length" in supported:
        targ_kwargs["group_by_length"] = True
    elif "train_sampling_strategy" in supported:
        targ_kwargs["train_sampling_strategy"] = "group_by_length"
    targs = TrainingArguments(**targ_kwargs)
    if args.finalize_from_checkpoints:
        import json

        ckpts = sorted(run_dir.glob("checkpoint-*"), key=lambda d: int(d.name.split("-")[1]))
        if not ckpts:
            raise SystemExit(f"no checkpoints found in {run_dir}")
        state = json.loads((ckpts[-1] / "trainer_state.json").read_text(encoding="utf-8"))
        best = state.get("best_model_checkpoint") or str(ckpts[-1])
        best = run_dir / Path(best).name  # path may have been stored absolute
        print(f"finalizing from {best.name} (best dev macro-F1 {state.get('best_metric')}, "
              f"epochs completed {state.get('epoch')})")
        model = AutoModelForSequenceClassification.from_pretrained(str(best))
        trainer = Trainer(model=model, args=targs, eval_dataset=ds["dev"],
                          data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=hf_metrics)
        log_history = state["log_history"]
        epochs_completed = state.get("epoch") or 0
        best_ckpt, best_metric = str(best), state.get("best_metric")
        losses = [h["loss"] for h in log_history if "loss" in h]
        train_loss = sum(losses) / len(losses) if losses else None
        # wall-clock time from the first to the last checkpoint file (training start is not recorded)
        train_minutes = None
        stopped_note = (f"training stopped by the user after {epochs_completed:g} of {args.epochs:g} epochs "
                        "to save time; best checkpoint by dev macro-F1 used")
    else:
        trainer = Trainer(
            model=model,
            args=targs,
            train_dataset=ds["train"],
            eval_dataset=ds["dev"],
            data_collator=DataCollatorWithPadding(tokenizer),
            compute_metrics=hf_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)],
        )
        t0 = time.time()
        train_out = trainer.train()
        train_minutes = (time.time() - t0) / 60
        print(f"training finished in {train_minutes:.1f} min")
        log_history = trainer.state.log_history
        epochs_completed = trainer.state.epoch or 0
        best_ckpt, best_metric = trainer.state.best_model_checkpoint, trainer.state.best_metric
        train_loss = train_out.training_loss
        stopped_note = None

    # ---- best checkpoint (by dev macro-F1) is loaded; evaluate on dev + held-out test ----
    # NOTE: Trainer.predict() may return rows in a different order (length-grouped sampling in
    # transformers 5), so predictions are computed here in the ORIGINAL row order.
    collator = DataCollatorWithPadding(tokenizer)

    def predict(split: str):
        mdl = trainer.model.eval()
        feats = ds[split].remove_columns(["label"])
        out = []
        with torch.inference_mode():
            for i in range(0, len(feats), 64):
                batch = collator([feats[j] for j in range(i, min(i + 64, len(feats)))])
                batch = {k: v.to(mdl.device) for k, v in batch.items()}
                out.append(torch.softmax(mdl(**batch).logits, dim=-1).cpu().numpy())
        return np.vstack(out)

    dev_proba = predict("dev")
    test_proba = predict("test")
    pos = classes[1]
    dev_metrics = compute_metrics(splits["dev"]["label"].tolist(), [classes[i] for i in dev_proba.argmax(1)], classes)
    sanity_ok = best_metric is None or abs(dev_metrics["f1_macro"] - best_metric) <= 0.01
    if not sanity_ok:
        print(f"WARNING: recomputed dev macro-F1 {dev_metrics['f1_macro']:.4f} differs from the "
              f"training-time best {best_metric:.4f} - check prediction/label alignment!")
    test_pred = [classes[i] for i in test_proba.argmax(1)]
    test_metrics = compute_metrics(splits["test"]["label"].tolist(), test_pred, classes,
                                   y_score=test_proba[:, 1], positive_label=pos)

    history = [h for h in log_history if "eval_f1_macro" in h or "loss" in h]
    meta = {
        "model": config.MODEL_KEYS["beto"], "pretrained": config.BETO_PRETRAINED, "task": task,
        "classes": classes, "max_length": max_len, "epochs_requested": args.epochs,
        "epochs_completed": round(epochs_completed, 2), "learning_rate": args.lr,
        "batch_size": args.batch_size, "device": device,
        "train_minutes": round(train_minutes, 1) if train_minutes is not None else None,
        "best_checkpoint": best_ckpt, "best_dev_f1_macro": best_metric,
        "train_size": len(splits["train"]), "dev_size": len(splits["dev"]), "test_size": len(splits["test"]),
        "train_loss": train_loss, "log_history": history, "note": stopped_note,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"), "smoke_test": args.smoke,
    }
    print(f"\nTEST accuracy={test_metrics['accuracy']:.4f} macroF1={test_metrics['f1_macro']:.4f} "
          f"weightedF1={test_metrics['f1_weighted']:.4f}")
    print(test_metrics["classification_report"])

    if args.smoke:
        print("smoke run OK (model not saved, metrics not written).")
        shutil.rmtree(run_dir, ignore_errors=True)
        return

    out_dir = config.beto_model_dir(task)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    save_json(meta, out_dir / "safespeak_meta.json")
    save_json({**test_metrics, "meta": meta}, config.metrics_path("beto", task, "test"))
    save_json(dev_metrics, config.metrics_path("beto", task, "dev"))
    pd.DataFrame({"text": splits["test"]["text"].values, "true": splits["test"]["label"].values,
                  "pred": test_pred, f"p_{pos}": test_proba[:, 1]}).to_csv(
        config.REPORTS_DIR / f"beto_{task}_test_predictions.csv", index=False, encoding="utf-8")
    if sanity_ok:
        shutil.rmtree(run_dir, ignore_errors=True)
    else:
        print(f"checkpoints kept in {run_dir} because the dev sanity check failed")
    print(f"saved model + tokenizer -> {out_dir}")


if __name__ == "__main__":
    main()
