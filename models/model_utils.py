"""Model loading utilities shared by training, evaluation and the app."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from preprocessing.clean_text import clean_for_beto, clean_for_tfidf
from utils import config


def clean_batch_tfidf(texts) -> list[str]:
    """Picklable batch cleaner used as the first step of the LR pipeline."""
    return [clean_for_tfidf(t) for t in texts]


def get_device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def lr_available(task: str) -> bool:
    return config.lr_model_path(task).exists()


def beto_available(task: str) -> bool:
    d = config.beto_model_dir(task)
    has_weights = any(d.glob("*.safetensors")) or (d / "pytorch_model.bin").exists()
    return (d / "config.json").exists() and has_weights


def available_models(task: str = "hate") -> list[str]:
    out = []
    if lr_available(task):
        out.append("lr")
    if beto_available(task):
        out.append("beto")
    return out


@lru_cache(maxsize=4)
def load_lr(task: str):
    import joblib

    bundle = joblib.load(config.lr_model_path(task))
    return bundle["pipeline"], bundle["meta"]


class BetoClassifier:
    """Thin wrapper: raw texts -> probability matrix ordered like ``classes``."""

    def __init__(self, model_dir: Path, max_length: int = config.BETO_MAX_LENGTH):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = get_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()
        id2label = self.model.config.id2label
        self.classes = [id2label[i] for i in range(len(id2label))]
        self.max_length = max_length

    def predict_proba(self, texts, batch_size: int = 32) -> np.ndarray:
        texts = [clean_for_beto(t) for t in texts]
        if not texts:
            return np.zeros((0, len(self.classes)))
        # sort by length so each batch is padded only to similar lengths (much faster on CPU),
        # then restore the original order
        order = np.argsort([len(t) for t in texts], kind="stable")
        out = np.zeros((len(texts), len(self.classes)), dtype=np.float32)
        with self.torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                idx = order[i:i + batch_size]
                enc = self.tokenizer([texts[j] for j in idx], truncation=True, max_length=self.max_length,
                                     padding=True, return_tensors="pt").to(self.device)
                logits = self.model(**enc).logits
                out[idx] = self.torch.softmax(logits, dim=-1).cpu().numpy()
        return out


@lru_cache(maxsize=4)
def load_beto(task: str) -> BetoClassifier:
    import torch

    torch.set_num_threads(max(1, (torch.get_num_threads())))
    meta_path = config.beto_model_dir(task) / "safespeak_meta.json"
    max_len = config.BETO_MAX_LENGTH
    if meta_path.exists():
        import json

        max_len = json.loads(meta_path.read_text(encoding="utf-8")).get("max_length", max_len)
    return BetoClassifier(config.beto_model_dir(task), max_length=max_len)
