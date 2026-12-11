"""PHASE 6: LIME explanations for SafeSpeak predictions.

LIME (Ribeiro et al., 2016) perturbs the input by removing words, queries the
*actual trained model* on every perturbed text, and fits a weighted linear
surrogate model locally. The surrogate's coefficients are the word
contributions shown in the app.

Explanations are local approximations of model behaviour. They are NOT proof
of harmful intent, and their fidelity is reported (R² of the surrogate).

    python -m explainability.lime_explainer "texto" --model lr
"""
from __future__ import annotations

import argparse
import html
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.predict import make_proba_fn  # noqa: E402
from utils import config  # noqa: E402

# Words, hashtags/mentions and emojis are the interpretable units.
_TOKEN_RE = re.compile(r"[@#]?\w+|[\U0001F000-\U0001FAFF☀-➿]", re.UNICODE)

DEFAULT_SAMPLES = {"lr": 2000, "beto": 300}


def lime_tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text)


@dataclass
class Explanation:
    task: str
    model_key: str
    explained_class: str
    class_probabilities: dict
    contributions: list = field(default_factory=list)   # [(word, weight)] sorted by |weight|
    intercept: float = 0.0
    local_prediction: float = 0.0
    fidelity_r2: float = 0.0
    num_samples: int = 0

    def summary(self, top: int = 3) -> str:
        pos = [w for w, v in self.contributions if v > 0][:top]
        neg = [w for w, v in self.contributions if v < 0][:top]
        p = self.class_probabilities[self.explained_class]
        parts = [f"The model assigns {p:.1%} probability to {self.explained_class}."]
        if pos:
            parts.append("Words pushing towards " + self.explained_class + ": " + ", ".join(f"«{w}»" for w in pos) + ".")
        if neg:
            parts.append("Words pushing away from it: " + ", ".join(f"«{w}»" for w in neg) + ".")
        parts.append(f"Local surrogate fidelity R² = {self.fidelity_r2:.2f} "
                     f"({'good' if self.fidelity_r2 >= 0.5 else 'low – interpret with caution'}).")
        return " ".join(parts)


def explain(text: str, model_key: str = "lr", task: str = "hate", num_features: int = 10,
            num_samples: int | None = None, explained_class: str | None = None,
            random_state: int = config.RANDOM_SEED) -> Explanation:
    from lime.lime_text import LimeTextExplainer

    classes = config.TASKS[task]["classes"]
    proba_fn = make_proba_fn(task, model_key)
    probs = proba_fn([text])[0]
    explained_class = explained_class or classes[1]  # always explain the harmful class
    label_idx = classes.index(explained_class)
    n = num_samples or DEFAULT_SAMPLES.get(model_key, 500)

    explainer = LimeTextExplainer(class_names=classes, split_expression=lime_tokenize, bow=True,
                                  random_state=random_state)
    exp = explainer.explain_instance(text, proba_fn, labels=(label_idx,), num_features=num_features,
                                     num_samples=n)
    return Explanation(
        task=task,
        model_key=model_key,
        explained_class=explained_class,
        class_probabilities={c: float(p) for c, p in zip(classes, probs)},
        contributions=[(str(w), float(v)) for w, v in exp.as_list(label=label_idx)],
        intercept=float(exp.intercept[label_idx]),
        local_prediction=float(exp.local_pred[0]) if exp.local_pred is not None else 0.0,
        fidelity_r2=float(exp.score),
        num_samples=n,
    )


def highlight_html(text: str, contributions: list[tuple[str, float]]) -> str:
    """Render the text with every explained word coloured by its contribution:
    red = pushes towards the harmful class, blue = pushes away. Unexplained words stay plain."""
    weights = dict(contributions)
    max_w = max((abs(v) for v in weights.values()), default=1.0) or 1.0
    out, last = [], 0
    for m in _TOKEN_RE.finditer(text):
        out.append(html.escape(text[last:m.start()]))
        tok = m.group(0)
        w = weights.get(tok)
        if w is None:
            out.append(html.escape(tok))
        else:
            alpha = 0.15 + 0.75 * abs(w) / max_w
            rgb = "192,57,43" if w > 0 else "36,113,163"
            out.append(
                f'<span title="{w:+.3f}" style="background:rgba({rgb},{alpha:.2f});'
                f'padding:2px 4px;border-radius:5px;font-weight:600;">{html.escape(tok)}</span>'
            )
        last = m.end()
    out.append(html.escape(text[last:]))
    return "".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--model", default="lr", choices=["lr", "beto"])
    ap.add_argument("--samples", type=int, default=None)
    args = ap.parse_args()
    e = explain(args.text, args.model, num_samples=args.samples)
    print(e.summary())
    for w, v in e.contributions:
        print(f"  {w:20s} {v:+.4f}")


if __name__ == "__main__":
    main()
