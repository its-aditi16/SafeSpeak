"""PHASE 3: TF-IDF + Logistic Regression baseline.

    python -m models.train_ml                 # task = hate
    python -m models.train_ml --task offensive

* The whole pipeline (cleaning -> TF-IDF -> LR) is a single scikit-learn
  object, so raw text goes in and probabilities come out (needed by LIME).
* TF-IDF is fitted on the TRAIN split only (it lives inside the pipeline).
* Hyper-parameters are selected on the DEV split by macro-F1.
* The TEST split is touched exactly once, after model selection.
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.metrics import compute_metrics  # noqa: E402
from models.model_utils import clean_batch_tfidf  # noqa: E402
from preprocessing.clean_text import tfidf_tokenizer  # noqa: E402
from utils import config  # noqa: E402
from utils.helpers import get_splits, save_json  # noqa: E402


def build_pipeline(C: float, class_weight, use_char: bool) -> Pipeline:
    word = TfidfVectorizer(
        tokenizer=tfidf_tokenizer, token_pattern=None, lowercase=False,
        ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True,
    )
    feats = [("word", word)]
    if use_char:
        feats.append(("char", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 5), min_df=2, max_df=0.95,
            sublinear_tf=True, lowercase=False, max_features=150_000,
        )))
    return Pipeline([
        ("clean", FunctionTransformer(clean_batch_tfidf)),
        ("tfidf", FeatureUnion(feats)),
        ("clf", LogisticRegression(C=C, class_weight=class_weight, max_iter=3000,
                                   solver="liblinear", random_state=config.RANDOM_SEED)),
    ])


def top_features(pipe: Pipeline, classes: list[str], k: int = 25) -> dict:
    """Global explanation: largest LR coefficients towards each class."""
    names = pipe.named_steps["tfidf"].get_feature_names_out()
    coef = pipe.named_steps["clf"].coef_[0]  # binary: positive -> classes[1]
    order = np.argsort(coef)
    fmt = lambda idx: [{"feature": str(names[i]), "weight": float(coef[i])} for i in idx]  # noqa: E731
    return {classes[1]: fmt(order[::-1][:k]), classes[0]: fmt(order[:k])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="hate", choices=list(config.TASKS))
    args = ap.parse_args()
    task = args.task
    classes = config.TASKS[task]["classes"]
    pos = classes[1]

    splits = get_splits(task)
    tr, dv, te = splits["train"], splits["dev"], splits["test"]
    print(f"[{task}] train={len(tr)} dev={len(dv)} test={len(te)}")
    print("train label distribution:", tr["label"].value_counts().to_dict())

    grid = list(itertools.product([0.3, 1.0, 3.0, 10.0, 30.0], [None, "balanced"], [False, True]))
    search = []
    best = None
    for C, cw, use_char in grid:
        t0 = time.time()
        pipe = build_pipeline(C, cw, use_char).fit(tr["text"], tr["label"])
        dev_pred = pipe.predict(dv["text"])
        f1m = f1_score(dv["label"], dev_pred, average="macro")
        row = {"C": C, "class_weight": cw or "none", "char_ngrams": use_char,
               "dev_f1_macro": round(float(f1m), 4), "fit_seconds": round(time.time() - t0, 1)}
        search.append(row)
        print("  ", row)
        if best is None or f1m > best[0]:
            best = (f1m, pipe, row)

    dev_f1, model, best_row = best
    print(f"best on dev: {best_row}")

    # ---- single evaluation on the held-out test split ----
    proba = model.predict_proba(te["text"])
    pos_idx = list(model.classes_).index(pos)
    pred = model.classes_[proba.argmax(1)]
    test_metrics = compute_metrics(te["label"], pred, classes, y_score=proba[:, pos_idx], positive_label=pos)
    dev_metrics = compute_metrics(dv["label"], model.predict(dv["text"]), classes)

    meta = {
        "model": config.MODEL_KEYS["lr"], "task": task, "classes": classes,
        "best_params": best_row, "hyperparameter_search_on_dev": search,
        "train_size": len(tr), "dev_size": len(dv), "test_size": len(te),
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    joblib.dump({"pipeline": model, "meta": meta}, config.lr_model_path(task))
    save_json({**test_metrics, "meta": meta}, config.metrics_path("lr", task, "test"))
    save_json(dev_metrics, config.metrics_path("lr", task, "dev"))
    save_json(top_features(model, classes), config.REPORTS_DIR / f"lr_{task}_top_features.json")
    pd.DataFrame({"text": te["text"], "true": te["label"], "pred": pred,
                  "p_" + pos: proba[:, pos_idx]}).to_csv(
        config.REPORTS_DIR / f"lr_{task}_test_predictions.csv", index=False, encoding="utf-8")

    print(f"\nTEST  accuracy={test_metrics['accuracy']:.4f}  macroF1={test_metrics['f1_macro']:.4f}  "
          f"weightedF1={test_metrics['f1_weighted']:.4f}")
    print(test_metrics["classification_report"])
    print(f"saved -> {config.lr_model_path(task)}")


if __name__ == "__main__":
    main()
