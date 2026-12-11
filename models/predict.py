"""Unified inference for SafeSpeak.

The user-facing category is derived from binary task models, each trained on
data annotated for that task (see utils/config.py::TASKS):

    p_hate >= 0.5                      -> HATE_SPEECH
    else, offensive model available:
        p_offensive >= 0.5             -> OFFENSIVE
        else                           -> NEUTRAL
    else (no offensive model trained)  -> NON_HATE  (offensive vs neutral not distinguished)

Confidence = probability of the decision taken at each step of that path
(the minimum along the path). If confidence < UNCERTAINTY_THRESHOLD the
prediction is flagged "Uncertain prediction – Human review recommended."

    python -m models.predict "texto en español" --model lr
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.model_utils import available_models, load_beto, load_lr  # noqa: E402
from utils import config  # noqa: E402
from utils.helpers import language_tag  # noqa: E402


@dataclass
class Prediction:
    text: str
    model: str
    category: str
    confidence: float
    uncertain: bool
    language: str
    task_probabilities: dict = field(default_factory=dict)  # task -> {class: prob}
    tasks_used: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def task_predict_proba(task: str, model_key: str, texts: list[str]) -> tuple[np.ndarray, list[str]]:
    """Probability matrix (n, n_classes) with columns in the task's class order."""
    classes = config.TASKS[task]["classes"]
    if model_key == "lr":
        pipe, _ = load_lr(task)
        proba = pipe.predict_proba(list(texts))
        order = [list(pipe.classes_).index(c) for c in classes]
        return proba[:, order], classes
    if model_key == "beto":
        clf = load_beto(task)
        proba = clf.predict_proba(list(texts))
        order = [clf.classes.index(c) for c in classes]
        return proba[:, order], classes
    raise ValueError(f"unknown model {model_key}")


def make_proba_fn(task: str, model_key: str):
    """Callable raw-texts -> probabilities (used by LIME)."""
    def fn(texts):
        return task_predict_proba(task, model_key, list(texts))[0]
    return fn


class SafeSpeakPredictor:
    def __init__(self, model_key: str = "lr"):
        if model_key not in available_models("hate"):
            raise RuntimeError(
                f"Model '{model_key}' for the hate task is not trained yet. "
                "Run `python -m models.train_ml` / `python -m models.train_beto`."
            )
        self.model_key = model_key
        # auxiliary tasks: use the same model family if trained, otherwise any trained family
        self.aux = {}
        for task in ("offensive", "sexism"):
            avail = available_models(task)
            if avail:
                self.aux[task] = model_key if model_key in avail else avail[0]

    @property
    def offensive_enabled(self) -> bool:
        return "offensive" in self.aux

    def predict(self, texts: list[str], batch_size: int = 64, progress=None) -> list[Prediction]:
        texts = ["" if t is None else str(t) for t in texts]
        results: list[Prediction] = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start:start + batch_size]
            hate_p, hate_cls = task_predict_proba("hate", self.model_key, chunk)
            aux_p = {t: task_predict_proba(t, m, chunk) for t, m in self.aux.items()}
            for i, text in enumerate(chunk):
                probs = {"hate": dict(zip(hate_cls, map(float, hate_p[i])))}
                for t, (p, cls) in aux_p.items():
                    probs[t] = dict(zip(cls, map(float, p[i])))
                results.append(self._decide(text, probs))
            if progress:
                progress(min(1.0, (start + len(chunk)) / max(1, len(texts))))
        return results

    def _decide(self, text: str, probs: dict) -> Prediction:
        p_hate = probs["hate"]["HATE_SPEECH"]
        if p_hate >= 0.5:
            cat, conf = "HATE_SPEECH", p_hate
        elif "offensive" in probs:
            p_off = probs["offensive"]["OFFENSIVE"]
            if p_off >= 0.5:
                cat, conf = "OFFENSIVE", min(1 - p_hate, p_off)
            else:
                cat, conf = "NEUTRAL", min(1 - p_hate, 1 - p_off)
        else:
            cat, conf = "NON_HATE", 1 - p_hate
        return Prediction(
            text=text,
            model=config.MODEL_KEYS[self.model_key],
            category=cat,
            confidence=float(conf),
            uncertain=bool(conf < config.UNCERTAINTY_THRESHOLD),
            language=language_tag(text),
            task_probabilities=probs,
            tasks_used=list(probs),
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="+")
    ap.add_argument("--model", default="lr", choices=["lr", "beto"])
    args = ap.parse_args()
    for p in SafeSpeakPredictor(args.model).predict(args.text):
        flag = f"  [{config.UNCERTAIN_MESSAGE}]" if p.uncertain else ""
        print(f"{p.category:12s} conf={p.confidence:.3f} lang={p.language}{flag}\n  {p.task_probabilities}\n  {p.text}")


if __name__ == "__main__":
    main()
