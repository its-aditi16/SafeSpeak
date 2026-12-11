"""Central configuration for SafeSpeak.

Every path, label name, task definition and threshold used across the
project lives here so that training, evaluation and the app agree.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "datasets"
RAW_DIR = DATA_DIR / "raw"
# SAFESPEAK_WORKDIR redirects generated artifacts (processed data, models, reports) to another
# folder. It is only used by tests so that they never touch the real project artifacts.
_WORK = Path(os.environ["SAFESPEAK_WORKDIR"]) if os.environ.get("SAFESPEAK_WORKDIR") else None
PROCESSED_DIR = (_WORK / "processed") if _WORK else DATA_DIR / "processed"
METADATA_DIR = (_WORK / "metadata") if _WORK else DATA_DIR / "metadata"
SAVED_MODELS_DIR = (_WORK / "saved_models") if _WORK else ROOT_DIR / "saved_models"
REPORTS_DIR = (_WORK / "reports") if _WORK else ROOT_DIR / "evaluation" / "reports"

for _d in (RAW_DIR, PROCESSED_DIR, METADATA_DIR, SAVED_MODELS_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Language & general
# --------------------------------------------------------------------------
LANGUAGE = "es"
RANDOM_SEED = 42

# --------------------------------------------------------------------------
# Datasets
# --------------------------------------------------------------------------
HATEVAL_REPO = "valeriobasile/HatEval"
HATEVAL_FILES = {
    "train": "data/train-00000-of-00001.parquet",
    "dev": "data/dev-00000-of-00001.parquet",
    "test": "data/test-00000-of-00001.parquet",
}
# Multilingual HateCheck (Röttger et al., 2022) - Spanish functional test suite.
# Used ONLY as an out-of-domain diagnostic test set, never for training.
HATECHECK_REPO = "Paul/hatecheck-spanish"

# --------------------------------------------------------------------------
# Tasks
# --------------------------------------------------------------------------
# SafeSpeak decomposes the 3-way problem (hate / offensive / neutral) into
# binary tasks, each trained ONLY on data that was annotated for that task:
#   hate      <- HatEval 2019 (Spanish) HS label
#   offensive <- MEX-A3T aggressiveness track (requires registration)
#   sexism    <- EXIST 2021 Spanish task1 (requires request form)
# HatEval HS=0 means "not hate speech towards immigrants/women"; it does NOT
# mean neutral (it contains insults and vulgarity), so it is never mapped to
# NEUTRAL.
TASKS = {
    "hate": {
        "classes": ["NON_HATE", "HATE_SPEECH"],
        "source": "HatEval",
        "processed_file": "hate_es.parquet",
        "description": "Hate speech against immigrants or women (HatEval HS).",
    },
    "offensive": {
        "classes": ["NON_OFFENSIVE", "OFFENSIVE"],
        "source": "MEX-A3T",
        "processed_file": "offensive_es.parquet",
        "description": "Aggressive / offensive language (MEX-A3T aggressiveness).",
    },
    "sexism": {
        "classes": ["NON_SEXIST", "SEXIST"],
        "source": "EXIST",
        "processed_file": "sexism_es.parquet",
        "description": "Sexist expressions (EXIST 2021 task 1). Shown as an extra indicator only.",
    },
}

# User-facing categories
CATEGORIES = {
    "HATE_SPEECH": {
        "title": "Hate Speech",
        "color": "#dc3c3d",
        "bg": "#FDECEA",
        "icon": "⛔",
        "definition": "Content attacking or promoting hostility against individuals or groups "
                      "based on identity characteristics.",
    },
    "OFFENSIVE": {
        "title": "Offensive Language",
        "color": "#f18a59",
        "bg": "#FEF5E7",
        "icon": "⚠️",
        "definition": "Abusive, insulting, vulgar or personally offensive language that does "
                      "not necessarily qualify as hate speech.",
    },
    "NEUTRAL": {
        "title": "Neutral",
        "color": "#0aac23",
        "bg": "#E9F7EF",
        "icon": "✅",
        "definition": "Ordinary, non-abusive communication.",
    },
    "NON_HATE": {
        "title": "Not Hate Speech",
        "color": "#257de0",
        "bg": "#EAF2F8",
        "icon": "ℹ️",
        "definition": "No hate speech detected. Offensive vs. neutral cannot be distinguished "
                      "because no offensive-language model is trained.",
    },
}

# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
BETO_PRETRAINED = "dccuchile/bert-base-spanish-wwm-cased"
MODEL_KEYS = {"lr": "TF-IDF + Logistic Regression", "beto": "BETO (fine-tuned)"}


def lr_model_path(task: str) -> Path:
    return SAVED_MODELS_DIR / f"lr_{task}.joblib"


def beto_model_dir(task: str) -> Path:
    return SAVED_MODELS_DIR / f"beto_{task}"


def metrics_path(model_key: str, task: str, split: str = "test") -> Path:
    return REPORTS_DIR / f"{model_key}_{task}_{split}_metrics.json"


# BETO training defaults (CPU friendly; tweets are short)
BETO_MAX_LENGTH = 128
BETO_BATCH_SIZE = 16
BETO_LR = 3e-5
BETO_EPOCHS = 3

# --------------------------------------------------------------------------
# Safety
# --------------------------------------------------------------------------
# A binary prediction whose top probability is below this value is reported
# as "Uncertain prediction - Human review recommended."
UNCERTAINTY_THRESHOLD = 0.65
UNCERTAIN_MESSAGE = "Uncertain prediction – Human review recommended."

APP_NAME = "SafeSpeak"
TAGLINE = "Making Digital Conversations Safer, One Message at a Time."

# --------------------------------------------------------------------------
# Chart palette (validated reference palette; categorical order is fixed)
# --------------------------------------------------------------------------
MODEL_COLORS = {"lr": "#257de0", "beto": "#f47230"}       # categorical slots 1, 2
SEQUENTIAL_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING = {"towards": "#dc3c3d", "away": "#257de0", "mid": "#efefef"}
TEXT_PRIMARY = "#0B1F3A"
TEXT_SECONDARY = "#5B6B82"
