"""Regenerate the results section of README.md from evaluation/reports/*.json.

    python scripts/update_readme_results.py

Everything between <!-- RESULTS:START --> and <!-- RESULTS:END --> is replaced,
so the README always shows the numbers produced by the saved models.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils import config  # noqa: E402
from utils.helpers import load_json  # noqa: E402

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def fmt(x):
    return "—" if x is None else f"{x:.4f}"


def build() -> str:
    lines = []
    mets = {m: load_json(config.metrics_path(m, "hate", "test")) for m in ("lr", "beto")}
    mets = {m: v for m, v in mets.items() if v}
    if not mets:
        return "_No trained models yet – run the training and evaluation commands above._"
    n = next(iter(mets.values()))["n_samples"]
    lines += [f"**Task:** hate speech vs. not hate speech · **Held-out test set:** HatEval 2019 Spanish "
              f"official test split after de-duplication (n = {n}).", "",
              "| Model | Accuracy | Precision (macro) | Recall (macro) | **F1 (macro)** | F1 (weighted) | ROC-AUC |",
              "|---|---|---|---|---|---|---|"]
    for m, v in mets.items():
        lines.append(f"| {config.MODEL_KEYS[m]} | {fmt(v['accuracy'])} | {fmt(v['precision_macro'])} | "
                     f"{fmt(v['recall_macro'])} | **{fmt(v['f1_macro'])}** | {fmt(v['f1_weighted'])} | "
                     f"{fmt(v.get('roc_auc'))} |")
    lines += ["", "Per-class results:", "",
              "| Model | Class | Precision | Recall | F1 | Support |", "|---|---|---|---|---|---|"]
    for m, v in mets.items():
        for lab, pc in v["per_class"].items():
            lines.append(f"| {config.MODEL_KEYS[m]} | {lab} | {fmt(pc['precision'])} | {fmt(pc['recall'])} | "
                         f"{fmt(pc['f1'])} | {pc['support']} |")
    lines += ["", "Confusion matrices (rows = true, columns = predicted, order NON_HATE, HATE_SPEECH):", ""]
    for m, v in mets.items():
        lines.append(f"- {config.MODEL_KEYS[m]}: `{v['confusion_matrix']}` "
                     f"(`evaluation/reports/{m}_hate_confusion.png`)")
    lines += ["", "**Uncertainty flag** (top probability < "
              f"{config.UNCERTAINTY_THRESHOLD:.0%} → “{config.UNCERTAIN_MESSAGE}”):", "",
              "| Model | Share of test flagged | Accuracy when confident | Accuracy when flagged |", "|---|---|---|---|"]
    for m, v in mets.items():
        ua = v.get("uncertainty_analysis", {})
        lines.append(f"| {config.MODEL_KEYS[m]} | {ua.get('share_uncertain', 0):.1%} | "
                     f"{(ua.get('accuracy_confident') or 0):.1%} | {(ua.get('accuracy_uncertain') or 0):.1%} |")

    hcs = {m: load_json(config.REPORTS_DIR / f"{m}_hate_hatecheck_metrics.json") for m in mets}
    hcs = {m: v for m, v in hcs.items() if v}
    if hcs:
        lines += ["", "**Cross-dataset generalisation & safety stress tests – HateCheck-ES** (3,745 hand-crafted "
                  "Spanish test cases; never used for training):", "",
                  "| Model | Accuracy | F1 (macro) | Recall on hateful |", "|---|---|---|---|"]
        for m, v in hcs.items():
            o = v["overall"]
            lines.append(f"| {config.MODEL_KEYS[m]} | {fmt(o['accuracy'])} | {fmt(o['f1_macro'])} | "
                         f"{fmt(o['per_class']['HATE_SPEECH']['recall'])} |")
        names = [s["description"] for s in next(iter(hcs.values()))["non_hateful_stress_tests"]]
        lines += ["", "False-positive rate (share wrongly flagged as hate) on **non-hateful** functionalities – "
                  "lower is better:", "",
                  "| Functionality | n | " + " | ".join(config.MODEL_KEYS[m] for m in hcs) + " |",
                  "|---|---|" + "---|" * len(hcs)]
        for i, name in enumerate(names):
            nn = next(iter(hcs.values()))["non_hateful_stress_tests"][i]["n"]
            vals = " | ".join(f"{v['non_hateful_stress_tests'][i]['false_positive_rate']:.1%}" for v in hcs.values())
            lines.append(f"| {name} | {nn} | {vals} |")
        lines += ["", "False-positive rate on non-hateful cases, per target group (HatEval covers only women "
                  "and immigrants; HateCheck-ES has no immigrant target):", "",
                  "| Target | in HatEval scope | " + " | ".join(config.MODEL_KEYS[m] for m in hcs) + " |",
                  "|---|---|" + "---|" * len(hcs)]
        targets = [t["target_ident"] for t in next(iter(hcs.values()))["per_target_identity"]]
        for i, t in enumerate(targets):
            vals = " | ".join(f"{v['per_target_identity'][i]['fpr_on_non_hateful']:.1%}" for v in hcs.values())
            scope = "yes" if next(iter(hcs.values()))["per_target_identity"][i]["in_hateval_scope"] else "no"
            lines.append(f"| {t} | {scope} | {vals} |")
    beto = mets.get("beto", {}).get("meta", {})
    if beto:
        mins = f", {beto['train_minutes']} min" if beto.get("train_minutes") is not None else ""
        lines += ["", f"BETO training: {beto.get('epochs_completed'):g} epochs on {beto.get('device')}{mins}, "
                  f"max_length {beto.get('max_length')}, lr {beto.get('learning_rate')}, "
                  f"best dev macro-F1 {fmt(beto.get('best_dev_f1_macro'))} "
                  f"({Path(str(beto.get('best_checkpoint'))).name})."]
        if beto.get("note"):
            lines += [f"Note: {beto['note']}."]
    lr = mets.get("lr", {}).get("meta", {})
    if lr:
        lines += [f"LR selected on dev: `{lr.get('best_params')}`."]
    return "\n".join(lines)


def main() -> None:
    readme = ROOT / "README.md"
    s = readme.read_text(encoding="utf-8")
    a, b = s.index(START) + len(START), s.index(END)
    readme.write_text(s[:a] + "\n" + build() + "\n" + s[b:], encoding="utf-8")
    print("README results section updated.")


if __name__ == "__main__":
    main()
