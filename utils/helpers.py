"""Small shared helpers (JSON IO, data loading, Spanish heuristic check)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from utils import config


class _NumpyEncoder(json.JSONEncoder):
    def default(self, o: Any):  # noqa: D401
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def save_json(obj: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, cls=_NumpyEncoder), encoding="utf-8")


def load_json(path: Path) -> Any | None:
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_task_data(task: str) -> pd.DataFrame:
    path = config.PROCESSED_DIR / config.TASKS[task]["processed_file"]
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m preprocessing.prepare_dataset` first."
        )
    return pd.read_parquet(path)


def get_splits(task: str) -> dict[str, pd.DataFrame]:
    df = load_task_data(task)
    return {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "dev", "test")}


# --------------------------------------------------------------------------
# Very light Spanish check (SafeSpeak is Spanish-only). This is a heuristic,
# not a language-identification model; it only flags text that is probably
# not Spanish so that the user knows the prediction is out of scope.
# --------------------------------------------------------------------------
_ES_MARKERS = {
    "de", "la", "que", "el", "en", "y", "a", "los", "se", "del", "las", "un", "por", "con", "no",
    "una", "su", "para", "es", "al", "lo", "como", "más", "mas", "pero", "sus", "le", "ya", "o",
    "este", "sí", "porque", "esta", "entre", "cuando", "muy", "sin", "sobre", "también", "me",
    "hasta", "hay", "donde", "quien", "desde", "todo", "nos", "durante", "todos", "uno", "les",
    "ni", "contra", "otros", "ese", "eso", "ante", "ellos", "e", "esto", "mí", "antes", "algunos",
    "qué", "unos", "yo", "otro", "otras", "otra", "él", "tanto", "esa", "estos", "mucho", "quienes",
    "nada", "muchos", "cual", "poco", "ella", "estar", "estas", "algunas", "algo", "nosotros", "mi",
    "mis", "tú", "te", "ti", "tu", "tus", "ellas", "nosotras", "vosotros", "os", "son", "están",
    "eres", "soy", "somos", "fue", "era", "tiene", "tienen", "hacer", "ser", "puta", "gente",
}
_EN_MARKERS = {
    "the", "and", "is", "are", "you", "of", "to", "in", "that", "it", "for", "with", "this", "was",
    "be", "have", "not", "they", "but", "what", "all", "were", "we", "when", "your", "can", "will",
}


def looks_spanish(text: str) -> bool:
    words = re.findall(r"[a-záéíóúñü]+", str(text).lower())
    if not words:
        return False
    if re.search(r"[ñ¿¡áéíóú]", str(text).lower()):
        return True
    es = sum(w in _ES_MARKERS for w in words)
    en = sum(w in _EN_MARKERS for w in words)
    if len(words) <= 3:
        return es >= en
    return es > en and es / len(words) >= 0.10


def language_tag(text: str) -> str:
    return "es" if looks_spanish(text) else "uncertain (possibly not Spanish)"
