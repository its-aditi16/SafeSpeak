"""PHASE 1 + 2: dataset acquisition, inspection, label standardisation and
leakage-safe splitting.

Usage (from the SafeSpeak/ folder):

    python -m preprocessing.prepare_dataset            # HatEval (+ HateCheck-ES, + optional datasets if present)
    python -m preprocessing.prepare_dataset --inspect-only

HatEval is a *gated* dataset on the Hugging Face Hub: accept its conditions at
https://huggingface.co/datasets/valeriobasile/HatEval and log in with
``hf auth login`` (or set the HF_TOKEN environment variable) first.

Outputs
-------
datasets/raw/<source>/...                original files, unmodified
datasets/processed/<task>_es.parquet     text | label | source_dataset | language | split | original columns
datasets/processed/<task>_es.csv         same, CSV
datasets/metadata/*.json                 inspection reports, label maps, licences, leakage log
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from preprocessing.clean_text import normalize_for_dedup  # noqa: E402
from utils import config  # noqa: E402
from utils.helpers import save_json  # noqa: E402

NEAR_DUP_THRESHOLD = 0.90  # cosine similarity on char n-grams

DATASET_CARDS = {
    "HatEval": {
        "name": "HatEval 2019 (SemEval-2019 Task 5), Spanish portion",
        "url": "https://huggingface.co/datasets/valeriobasile/HatEval",
        "license": "CC BY-NC 4.0 (non-commercial; attribution required)",
        "access": "Gated on Hugging Face: accept the dataset conditions while logged in.",
        "citation": (
            "Basile, V., Bosco, C., Fersini, E., Nozza, D., Patti, V., Rangel Pardo, F. M., "
            "Rosso, P., & Sanguinetti, M. (2019). SemEval-2019 Task 5: Multilingual Detection of "
            "Hate Speech Against Immigrants and Women in Twitter. Proceedings of the 13th "
            "International Workshop on Semantic Evaluation, 54-63. https://aclanthology.org/S19-2007"
        ),
        "annotations": {
            "HS": "1 = hate speech against immigrants or women is present; 0 = absent",
            "TR": "Target range, only meaningful when HS=1: 0 = generic group, 1 = specific individual",
            "AG": "Aggressiveness, only meaningful when HS=1: 1 = aggressive, 0 = not aggressive",
        },
        "label_mapping": {
            "HS=1": "HATE_SPEECH",
            "HS=0": "NON_HATE (NOT 'NEUTRAL': HS=0 tweets may still be insulting, vulgar or "
                    "hateful towards targets outside the annotation scope)",
            "TR, AG": "kept as metadata; not used as training targets",
        },
    },
    "HateCheck-ES": {
        "name": "Multilingual HateCheck - Spanish functional tests",
        "url": "https://huggingface.co/datasets/Paul/hatecheck-spanish",
        "license": "CC BY 4.0",
        "access": "Public",
        "citation": (
            "Röttger, P., Seelawi, H., Nozza, D., Talat, Z., & Vidgen, B. (2022). Multilingual "
            "HateCheck: Functional Tests for Multilingual Hate Speech Detection Models. "
            "Proceedings of the 6th Workshop on Online Abuse and Harms (WOAH), 154-169."
        ),
        "usage": "Out-of-domain diagnostic TEST set only (identity terms, negation, counter-speech, "
                 "quotations, profanity). Never used for training or model selection.",
        "label_mapping": {"hateful": "HATE_SPEECH", "non-hateful": "NON_HATE"},
    },
    "MEX-A3T": {
        "name": "MEX-A3T aggressiveness identification (Mexican Spanish)",
        "url": "https://sites.google.com/view/mex-a3t",
        "license": "Research use; data released to registered participants (password-protected).",
        "access": "Register as a participant / contact mex.a3t@gmail.com, then place the files in "
                  "datasets/raw/mexa3t/ (see README).",
        "citation": (
            "Aragón, M. E., Jarquín-Vásquez, H., Montes-y-Gómez, M., Escalante, H. J., Villaseñor-"
            "Pineda, L., Gómez-Adorno, H., Posadas-Durán, J. P., & Bel-Enguix, G. (2020). Overview of "
            "MEX-A3T at IberLEF 2020: Fake News and Aggressiveness Analysis in Mexican Spanish. "
            "IberLEF 2020, CEUR-WS vol. 2664."
        ),
        "label_mapping": {"1 (aggressive)": "OFFENSIVE", "0 (non-aggressive)": "NON_OFFENSIVE"},
    },
    "EXIST": {
        "name": "EXIST 2021 sexism identification, Spanish subset (task 1)",
        "url": "https://nlp.uned.es/exist2021/",
        "license": "Research use only; access granted via request form.",
        "access": "Request access via the form on the EXIST 2021 site, then place the TSV files in "
                  "datasets/raw/exist/.",
        "citation": (
            "Rodríguez-Sánchez, F., Carrillo-de-Albornoz, J., Plaza, L., Gonzalo, J., Rosso, P., "
            "Comet, M., & Donoso, T. (2021). Overview of EXIST 2021: sEXism Identification in Social "
            "neTworks. Procesamiento del Lenguaje Natural, 67, 195-207."
        ),
        "label_mapping": {"sexist": "SEXIST", "non-sexist": "NON_SEXIST"},
        "note": "Sexist content is NOT automatically mapped to HATE_SPEECH: EXIST's definition of "
                "sexism (incl. stereotyping, objectification) is broader than HatEval's hate speech.",
    },
}


# ==========================================================================
# Download helpers
# ==========================================================================
def _hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


def download_hateval() -> dict[str, Path]:
    """Download the original HatEval parquet files (all languages) into datasets/raw/hateval/."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    out_dir = config.RAW_DIR / "hateval"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for split, filename in config.HATEVAL_FILES.items():
        target = out_dir / f"{split}.parquet"
        if target.exists():
            paths[split] = target
            continue
        try:
            cached = hf_hub_download(
                repo_id=config.HATEVAL_REPO, repo_type="dataset", filename=filename, token=_hf_token()
            )
        except (GatedRepoError, HfHubHTTPError) as exc:
            raise SystemExit(
                "\n[HatEval] Download failed: the dataset is GATED on the Hugging Face Hub.\n"
                "  1. Log in at https://huggingface.co and open "
                "https://huggingface.co/datasets/valeriobasile/HatEval\n"
                "  2. Click 'Agree and access repository' (licence: CC BY-NC 4.0).\n"
                "  3. Create a read token at https://huggingface.co/settings/tokens and run\n"
                "       hf auth login        (or set HF_TOKEN=<token>)\n"
                "  4. Re-run: python -m preprocessing.prepare_dataset\n"
                "  Manual alternative: download data/{train,dev,test}-00000-of-00001.parquet from the\n"
                f"  dataset page and save them as {out_dir}\\{{train,dev,test}}.parquet\n"
                f"  (original error: {type(exc).__name__}: {str(exc).splitlines()[0]})"
            ) from None
        target.write_bytes(Path(cached).read_bytes())
        paths[split] = target
    return paths


def download_hatecheck() -> Path | None:
    out = config.RAW_DIR / "hatecheck_es" / "hatecheck_spanish.csv"
    if out.exists():
        return out
    try:
        from datasets import load_dataset

        ds = load_dataset(config.HATECHECK_REPO, token=_hf_token())
        split = list(ds.keys())[0]
        out.parent.mkdir(parents=True, exist_ok=True)
        ds[split].to_pandas().to_csv(out, index=False)
        return out
    except Exception as exc:  # noqa: BLE001
        print(f"[HateCheck-ES] not available ({type(exc).__name__}: {exc}). Skipping diagnostic set.")
        return None


# ==========================================================================
# Inspection
# ==========================================================================
def inspect_frame(df: pd.DataFrame, name: str, label_cols: list[str], text_col: str = "text") -> dict:
    report: dict = {
        "name": name,
        "n_rows": int(len(df)),
        "columns": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values": {c: int(v) for c, v in df.isna().sum().items()},
        "empty_texts": int((df[text_col].fillna("").str.strip() == "").sum()),
        "exact_duplicate_texts": int(df[text_col].duplicated().sum()),
        "label_distribution": {},
        "text_length_chars": {k: float(v) for k, v in df[text_col].fillna("").str.len().describe().items()},
        "text_length_words": {
            k: float(v) for k, v in df[text_col].fillna("").str.split().str.len().describe().items()
        },
    }
    for col in label_cols:
        if col in df:
            report["label_distribution"][col] = {str(k): int(v) for k, v in df[col].value_counts().sort_index().items()}
    return report


# ==========================================================================
# Leakage control (shared by all tasks)
# ==========================================================================
def _drop_conflicts_and_exact_dups(df: pd.DataFrame, log: dict) -> pd.DataFrame:
    df = df.copy()
    df["_key"] = df["text"].map(normalize_for_dedup)
    df = df[df["_key"].str.len() > 0]
    # Same normalised text with different labels -> ambiguous -> excluded
    n_labels = df.groupby("_key")["label"].transform("nunique")
    conflicts = df[n_labels > 1]
    log["conflicting_label_rows_removed"] = int(len(conflicts))
    df = df[n_labels == 1]
    # Exact (normalised) duplicates inside each split -> keep first
    before = len(df)
    df = df.drop_duplicates(subset=["split", "_key"], keep="first")
    log["within_split_duplicates_removed"] = int(before - len(df))
    return df


def _remove_cross_split_overlap(df: pd.DataFrame, log: dict) -> pd.DataFrame:
    """Exact and near-duplicate removal across splits. The held-out test split is never
    modified by this step: overlaps are removed from train (and dev)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.neighbors import NearestNeighbors

    removed_exact = removed_near = 0
    for protected, pruned in (("test", "dev"), ("test", "train"), ("dev", "train")):
        prot = df[df["split"] == protected]
        prun = df[df["split"] == pruned]
        if prot.empty or prun.empty:
            continue
        # exact
        mask_exact = prun["_key"].isin(set(prot["_key"]))
        removed_exact += int(mask_exact.sum())
        drop_idx = set(prun.index[mask_exact])
        # near-duplicates: cosine on char 3-5 grams
        remaining = prun[~mask_exact]
        if len(remaining):
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
            vec.fit(pd.concat([prot["_key"], remaining["_key"]]))
            nn = NearestNeighbors(n_neighbors=1, metric="cosine").fit(vec.transform(prot["_key"]))
            dist, _ = nn.kneighbors(vec.transform(remaining["_key"]))
            near = remaining.index[(1 - dist[:, 0]) >= NEAR_DUP_THRESHOLD]
            removed_near += len(near)
            drop_idx |= set(near)
        df = df.drop(index=list(drop_idx))
    log["cross_split_exact_overlaps_removed"] = removed_exact
    log["cross_split_near_duplicates_removed"] = removed_near
    log["near_duplicate_threshold_cosine_char_3_5grams"] = NEAR_DUP_THRESHOLD
    return df


def finalize_task_frame(df: pd.DataFrame, task: str) -> tuple[pd.DataFrame, dict]:
    log: dict = {"task": task, "rows_in": int(len(df))}
    df = df[df["text"].notna()].copy()
    df["text"] = df["text"].astype(str)
    df = _drop_conflicts_and_exact_dups(df, log)
    df = _remove_cross_split_overlap(df, log)
    df = df.drop(columns=["_key"]).reset_index(drop=True)
    log["rows_out"] = int(len(df))
    log["final_split_label_counts"] = {
        s: {k: int(v) for k, v in g["label"].value_counts().items()} for s, g in df.groupby("split")
    }
    counts = df[df["split"] == "train"]["label"].value_counts()
    log["train_imbalance_ratio_majority_to_minority"] = (
        round(float(counts.max() / counts.min()), 3) if len(counts) > 1 else None
    )
    return df, log


def _save_task(df: pd.DataFrame, task: str, log: dict) -> None:
    fname = config.TASKS[task]["processed_file"]
    cols = ["text", "label", "source_dataset", "language", "split"]
    extra = [c for c in df.columns if c not in cols]
    df = df[cols + extra]
    df.to_parquet(config.PROCESSED_DIR / fname, index=False)
    df.to_csv(config.PROCESSED_DIR / fname.replace(".parquet", ".csv"), index=False, encoding="utf-8")
    save_json(log, config.METADATA_DIR / f"{task}_leakage_and_split_log.json")
    print(f"[{task}] saved {len(df)} rows -> datasets/processed/{fname}")
    print(json.dumps(log["final_split_label_counts"], indent=2))


# ==========================================================================
# Task builders
# ==========================================================================
def build_hate_task(inspect_only: bool = False) -> pd.DataFrame | None:
    paths = download_hateval()
    frames = []
    inspection = {"source": DATASET_CARDS["HatEval"], "raw_all_languages": {}, "spanish": {}}
    for split, p in paths.items():
        raw = pd.read_parquet(p)
        raw = raw.drop(columns=[c for c in raw.columns if c.startswith("__index_level")], errors="ignore")
        inspection["raw_all_languages"][split] = {
            "n_rows": int(len(raw)),
            "language_values": {str(k): int(v) for k, v in raw["language"].value_counts().items()},
        }
        es = raw[raw["language"].str.lower().str.strip() == "es"].copy()
        rep = inspect_frame(es, f"HatEval-es/{split}", ["HS", "TR", "AG", "target"])
        # Consistency check of the annotation scheme: TR/AG should be 0 when HS=0
        rep["rows_HS0_with_TR_or_AG_1"] = int(((es["HS"] == 0) & ((es["TR"] == 1) | (es["AG"] == 1))).sum())
        rep["crosstab_HS_AG"] = {
            f"HS={i}": {f"AG={j}": int(v) for j, v in row.items()}
            for i, row in pd.crosstab(es["HS"], es["AG"]).iterrows()
        }
        inspection["spanish"][split] = rep
        es["split"] = split
        frames.append(es)
    save_json(inspection, config.METADATA_DIR / "hateval_inspection.json")
    print("[HatEval] inspection written to datasets/metadata/hateval_inspection.json")
    for split, rep in inspection["spanish"].items():
        print(f"  {split:5s}: n={rep['n_rows']}, HS={rep['label_distribution'].get('HS')}, "
              f"missing={sum(rep['missing_values'].values())}, dup_texts={rep['exact_duplicate_texts']}")
    if inspect_only:
        return None

    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"id": "original_id"})
    df["label"] = np.where(df["HS"] == 1, "HATE_SPEECH", "NON_HATE")
    df["source_dataset"] = "HatEval"
    df["language"] = config.LANGUAGE
    df, log = finalize_task_frame(df, "hate")
    log["split_strategy"] = ("Official HatEval train/dev/test splits (comparable to SemEval-2019). "
                             "dev = validation for model selection; test = held-out.")
    _save_task(df, "hate", log)
    return df


def build_hatecheck() -> pd.DataFrame | None:
    path = download_hatecheck()
    if path is None:
        return None
    raw = pd.read_csv(path)
    text_col = "test_case" if "test_case" in raw else "text"
    rep = inspect_frame(raw.rename(columns={text_col: "text"}), "HateCheck-ES",
                        ["label_gold", "functionality", "target_ident"])
    save_json({"source": DATASET_CARDS["HateCheck-ES"], "inspection": rep},
              config.METADATA_DIR / "hatecheck_es_inspection.json")
    df = pd.DataFrame({
        "text": raw[text_col],
        "label": raw["label_gold"].map({"hateful": "HATE_SPEECH", "non-hateful": "NON_HATE"}),
        "source_dataset": "HateCheck-ES",
        "language": config.LANGUAGE,
        "split": "diagnostic_test",
        "functionality": raw.get("functionality"),
        "target_ident": raw.get("target_ident"),
    })
    df = df.dropna(subset=["text", "label"]).drop_duplicates(subset=["text"])
    df.to_parquet(config.PROCESSED_DIR / "hatecheck_es_diagnostic.parquet", index=False)
    print(f"[HateCheck-ES] {len(df)} diagnostic test cases -> datasets/processed/hatecheck_es_diagnostic.parquet")
    return df


def _read_mexa3t(raw_dir: Path) -> pd.DataFrame | None:
    """Accepts either the official 'text file + labels file' layout
    (e.g. mex20_train.txt + mex20_train_labels.txt) or a CSV/TSV with text,label columns."""
    if not raw_dir.exists():
        return None
    frames = []
    for txt in sorted(raw_dir.glob("*.txt")):
        if txt.stem.endswith("_labels"):
            continue
        lab = txt.with_name(f"{txt.stem}_labels.txt")
        if not lab.exists():
            continue
        texts = txt.read_text(encoding="utf-8").splitlines()
        labels = lab.read_text(encoding="utf-8").splitlines()
        if len(texts) != len(labels):
            print(f"[MEX-A3T] {txt.name}: {len(texts)} texts vs {len(labels)} labels - skipped")
            continue
        split = "test" if "test" in txt.stem else "train"
        frames.append(pd.DataFrame({"text": texts, "orig_label": labels, "split": split}))
    for tab in sorted(list(raw_dir.glob("*.csv")) + list(raw_dir.glob("*.tsv"))):
        sep = "\t" if tab.suffix == ".tsv" else ","
        t = pd.read_csv(tab, sep=sep)
        if {"text", "label"} <= set(t.columns):
            split = "test" if "test" in tab.stem else "train"
            frames.append(pd.DataFrame({"text": t["text"], "orig_label": t["label"], "split": split}))
    return pd.concat(frames, ignore_index=True) if frames else None


def _stratified_dev(df: pd.DataFrame, frac: float = 0.1) -> pd.DataFrame:
    from sklearn.model_selection import train_test_split

    tr = df[df["split"] == "train"]
    if (df["split"] == "test").sum() == 0:
        tr, te = train_test_split(tr, test_size=0.15, stratify=tr["label"], random_state=config.RANDOM_SEED)
        df.loc[te.index, "split"] = "test"
    tr = df[df["split"] == "train"]
    _, dv = train_test_split(tr, test_size=frac, stratify=tr["label"], random_state=config.RANDOM_SEED)
    df.loc[dv.index, "split"] = "dev"
    return df


def build_offensive_task() -> pd.DataFrame | None:
    raw = _read_mexa3t(config.RAW_DIR / "mexa3t")
    if raw is None:
        print("[MEX-A3T] no files in datasets/raw/mexa3t/ -> OFFENSIVE task not built (see README).")
        return None
    raw["orig_label"] = raw["orig_label"].astype(str).str.strip()
    raw = raw[raw["orig_label"].isin(["0", "1"])]
    raw["label"] = np.where(raw["orig_label"] == "1", "OFFENSIVE", "NON_OFFENSIVE")
    raw["source_dataset"] = "MEX-A3T"
    raw["language"] = config.LANGUAGE
    save_json({"source": DATASET_CARDS["MEX-A3T"], "inspection": inspect_frame(raw, "MEX-A3T", ["orig_label"])},
              config.METADATA_DIR / "mexa3t_inspection.json")
    raw = _stratified_dev(raw)
    df, log = finalize_task_frame(raw, "offensive")
    log["split_strategy"] = "Official test if labelled, else stratified 85/15; dev = stratified 10% of train."
    _save_task(df, "offensive", log)
    return df


def build_sexism_task() -> pd.DataFrame | None:
    raw_dir = config.RAW_DIR / "exist"
    files = sorted(raw_dir.glob("*.tsv")) if raw_dir.exists() else []
    if not files:
        print("[EXIST] no TSV files in datasets/raw/exist/ -> sexism indicator not built (see README).")
        return None
    frames = []
    for f in files:
        t = pd.read_csv(f, sep="\t", quoting=3)
        if not {"language", "text", "task1"} <= set(t.columns):
            continue
        t = t[t["language"] == "es"]
        t["split"] = "test" if "test" in f.stem.lower() else "train"
        frames.append(t)
    if not frames:
        return None
    raw = pd.concat(frames, ignore_index=True)
    raw = raw[raw["task1"].isin(["sexist", "non-sexist"])]
    raw["label"] = np.where(raw["task1"] == "sexist", "SEXIST", "NON_SEXIST")
    raw["source_dataset"] = "EXIST"
    raw["language"] = config.LANGUAGE
    save_json({"source": DATASET_CARDS["EXIST"], "inspection": inspect_frame(raw, "EXIST-es", ["task1", "task2"])},
              config.METADATA_DIR / "exist_inspection.json")
    raw = _stratified_dev(raw)
    df, log = finalize_task_frame(raw, "sexism")
    _save_task(df, "sexism", log)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inspect-only", action="store_true", help="Only download + inspect HatEval")
    args = ap.parse_args()

    save_json(DATASET_CARDS, config.METADATA_DIR / "dataset_cards.json")
    hate = build_hate_task(inspect_only=args.inspect_only)
    if args.inspect_only:
        return
    build_hatecheck()
    off = build_offensive_task()
    build_sexism_task()

    availability = {
        "hate": hate is not None,
        "offensive": off is not None,
        "three_class_supported": hate is not None and off is not None,
    }
    save_json(availability, config.METADATA_DIR / "task_availability.json")
    if not availability["three_class_supported"]:
        print("\nNOTE: only the binary HATE_SPEECH vs NON_HATE task is supported by the available data.\n"
              "      HatEval's non-hate class is NOT neutral, so no 3-class ground truth is created.\n"
              "      Add MEX-A3T files to datasets/raw/mexa3t/ to enable the OFFENSIVE category.")


if __name__ == "__main__":
    main()
