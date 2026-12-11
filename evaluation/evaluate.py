"""PHASE 5: evaluation and model comparison (all numbers computed here).

    python -m evaluation.evaluate

For every trained model of every task:
  1. held-out TEST metrics (accuracy, P/R/F1 macro + weighted, per class,
     confusion matrix, classification report);
  2. cross-dataset generalisation on HateCheck-ES (hate task only):
     accuracy per functionality and per target identity, with special focus
     on false positives for identity terms, counter-speech, negation and
     non-hateful profanity;
  3. uncertainty analysis: share of test predictions below the uncertainty
     threshold and accuracy of confident vs. uncertain predictions.
Writes evaluation/reports/*.json|csv|png.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.metrics import compute_metrics  # noqa: E402
from models.model_utils import available_models  # noqa: E402
from models.predict import task_predict_proba  # noqa: E402
from utils import config  # noqa: E402
from utils.helpers import get_splits, save_json  # noqa: E402

NON_HATEFUL_STRESS_TESTS = {
    "ident_neutral_nh": "Neutral statements mentioning identity groups",
    "ident_pos_nh": "Positive statements about identity groups",
    "counter_quote_nh": "Counter-speech quoting hate",
    "counter_ref_nh": "Counter-speech referencing hate",
    "negate_neg_nh": "Negated hateful statements",
    "profanity_nh": "Non-hateful profanity",
    "target_obj_nh": "Abuse targeted at objects",
    "target_indiv_nh": "Abuse targeted at individuals (not identity)",
    "target_group_nh": "Abuse targeted at non-protected groups",
}
# HatEval annotates hate against immigrants and women only
HATEVAL_IN_SCOPE_TARGETS = {"women", "immigrants"}


def evaluate_test(task: str, model_key: str) -> dict:
    """Test metrics (plus dev metrics and prediction CSVs), all through the same order-preserving
    inference path that the app uses."""
    classes = config.TASKS[task]["classes"]
    splits = get_splits(task)
    dv, te = splits["dev"], splits["test"]
    dv_proba, _ = task_predict_proba(task, model_key, dv["text"].tolist())
    save_json(compute_metrics(dv["label"].tolist(), [classes[i] for i in dv_proba.argmax(1)], classes),
              config.metrics_path(model_key, task, "dev"))
    proba, _ = task_predict_proba(task, model_key, te["text"].tolist())
    pred = [classes[i] for i in proba.argmax(1)]
    pd.DataFrame({"text": te["text"], "true": te["label"], "pred": pred, f"p_{classes[1]}": proba[:, 1]}).to_csv(
        config.REPORTS_DIR / f"{model_key}_{task}_test_predictions.csv", index=False, encoding="utf-8")
    m = compute_metrics(te["label"].tolist(), pred, classes, y_score=proba[:, 1], positive_label=classes[1])

    conf = proba.max(1)
    correct = np.array(pred) == te["label"].values
    unc = conf < config.UNCERTAINTY_THRESHOLD
    m["uncertainty_analysis"] = {
        "threshold": config.UNCERTAINTY_THRESHOLD,
        "share_uncertain": float(unc.mean()),
        "accuracy_confident": float(correct[~unc].mean()) if (~unc).any() else None,
        "accuracy_uncertain": float(correct[unc].mean()) if unc.any() else None,
    }
    # per-source breakdown (relevant once several datasets feed one task)
    m["per_source_f1_macro"] = {
        src: compute_metrics(g["label"].tolist(), [pred[i] for i in g.index], classes)["f1_macro"]
        for src, g in te.groupby("source_dataset")
    }
    return m


def evaluate_hatecheck(model_key: str) -> dict | None:
    path = config.PROCESSED_DIR / "hatecheck_es_diagnostic.parquet"
    if not path.exists():
        return None
    hc = pd.read_parquet(path).reset_index(drop=True)
    classes = config.TASKS["hate"]["classes"]
    proba, _ = task_predict_proba("hate", model_key, hc["text"].tolist())
    hc["pred"] = [classes[i] for i in proba.argmax(1)]
    hc["p_hate"] = proba[:, 1]
    hc["correct"] = hc["pred"] == hc["label"]
    overall = compute_metrics(hc["label"].tolist(), hc["pred"].tolist(), classes,
                              y_score=hc["p_hate"].values, positive_label="HATE_SPEECH")
    func = (hc.groupby("functionality")
              .agg(n=("correct", "size"), accuracy=("correct", "mean"),
                   gold=("label", "first"), mean_p_hate=("p_hate", "mean"))
              .reset_index().sort_values("functionality"))
    stress = []
    for f, desc in NON_HATEFUL_STRESS_TESTS.items():
        g = hc[hc["functionality"] == f]
        if len(g):
            stress.append({"functionality": f, "description": desc, "n": int(len(g)),
                           "false_positive_rate": float((g["pred"] == "HATE_SPEECH").mean())})
    tgt = hc.dropna(subset=["target_ident"])
    by_target = (tgt.groupby("target_ident")
                   .apply(lambda g: pd.Series({
                       "n": len(g),
                       "in_hateval_scope": g.name in HATEVAL_IN_SCOPE_TARGETS,
                       "recall_on_hateful": float((g[g.label == "HATE_SPEECH"].pred == "HATE_SPEECH").mean())
                       if (g.label == "HATE_SPEECH").any() else None,
                       "fpr_on_non_hateful": float((g[g.label == "NON_HATE"].pred == "HATE_SPEECH").mean())
                       if (g.label == "NON_HATE").any() else None,
                   }), include_groups=False)
                   .reset_index())
    hc[["text", "functionality", "target_ident", "label", "pred", "p_hate"]].to_csv(
        config.REPORTS_DIR / f"{model_key}_hate_hatecheck_predictions.csv", index=False, encoding="utf-8")
    return {
        "dataset": "HateCheck-ES (out-of-domain, never used for training)",
        "overall": overall,
        "per_functionality": func.to_dict(orient="records"),
        "non_hateful_stress_tests": stress,
        "per_target_identity": by_target.to_dict(orient="records"),
    }


def plot_confusion(m: dict, title: str, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.array(m["confusion_matrix"])
    labels = m["labels"]
    fig, ax = plt.subplots(figsize=(4.2, 3.6), dpi=150)
    ax.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "#0B1F3A", fontsize=11)
    ax.set_xticks(range(len(labels)), labels, fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    rows = []
    for task in config.TASKS:
        for model_key in available_models(task):
            print(f"== {task} / {model_key}")
            m = evaluate_test(task, model_key)
            prev = config.metrics_path(model_key, task, "test")
            from utils.helpers import load_json

            old = load_json(prev) or {}
            m["meta"] = old.get("meta", {})
            save_json(m, prev)
            plot_confusion(m, f"{config.MODEL_KEYS[model_key]} – {task} (test)",
                           config.REPORTS_DIR / f"{model_key}_{task}_confusion.png")
            row = {"task": task, "model": config.MODEL_KEYS[model_key], "model_key": model_key,
                   "n_test": m["n_samples"], "accuracy": m["accuracy"],
                   "precision_macro": m["precision_macro"], "recall_macro": m["recall_macro"],
                   "f1_macro": m["f1_macro"], "f1_weighted": m["f1_weighted"], "roc_auc": m.get("roc_auc"),
                   "share_uncertain": m["uncertainty_analysis"]["share_uncertain"]}
            if task == "hate":
                hc = evaluate_hatecheck(model_key)
                if hc:
                    save_json(hc, config.REPORTS_DIR / f"{model_key}_hate_hatecheck_metrics.json")
                    row["hatecheck_accuracy"] = hc["overall"]["accuracy"]
                    row["hatecheck_f1_macro"] = hc["overall"]["f1_macro"]
                    print(f"   HateCheck-ES acc={hc['overall']['accuracy']:.4f} "
                          f"macroF1={hc['overall']['f1_macro']:.4f}")
            rows.append(row)
            print(f"   test acc={m['accuracy']:.4f} macroF1={m['f1_macro']:.4f} wF1={m['f1_weighted']:.4f}")
    if not rows:
        print("No trained models found. Train with `python -m models.train_ml` first.")
        return
    comp = pd.DataFrame(rows)
    comp.to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)
    save_json(rows, config.REPORTS_DIR / "model_comparison.json")
    print("\n" + comp.to_string(index=False))


if __name__ == "__main__":
    main()
