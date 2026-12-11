# 🛡️ SafeSpeak

**Spanish Hate Speech & Offensive Language Detection using NLP and Explainable AI**

*Making Digital Conversations Safer, One Message at a Time.*

SafeSpeak is a Spanish-only text classification system with a traditional machine-learning baseline
(TF-IDF + Logistic Regression), a fine-tuned Spanish transformer (BETO), LIME explanations and an
interactive Streamlit dashboard. It is an **assistive** tool for human moderators: it never deletes or
censors content, and its predictions are suggestions, not proof of harmful intent.

![Text Analyzer](docs/screenshots/02_text_analyzer.png)

---

## Contents
1. [Problem statement & objectives](#1-problem-statement--objectives)
2. [Datasets, licences and label mapping](#2-datasets-licences-and-label-mapping)
3. [Technologies](#3-technologies)
4. [System architecture](#4-system-architecture)
5. [Installation](#5-installation)
6. [Dataset preparation](#6-dataset-preparation)
7. [Model training](#7-model-training)
8. [Evaluation](#8-evaluation)
9. [Running the application](#9-running-the-application)
10. [Results](#10-results)
11. [Limitations](#11-limitations)
12. [Future enhancements](#12-future-enhancements)
13. [References](#13-references)

---

## 1. Problem statement & objectives

Spanish-language social media receives large volumes of content every day, some of which contains hate
speech, discriminatory expressions or abusive language. Manual review is slow and inconsistent.

**Objectives**
- Detect potentially harmful Spanish text using only Spanish data, with no translation.
- Compare a transparent linear baseline with a fine-tuned transformer on a held-out test set (macro-F1
  as the primary metric).
- Explain every prediction with LIME, and report how faithful the explanation is.
- Measure safety-relevant failure modes: false positives on identity terms, counter-speech, negation and
  profanity.
- Provide an interactive dashboard for single-text analysis, CSV batch analysis, explanations, analytics and
  evaluation.

## 2. Datasets, licences and label mapping

| Dataset | Role | Access | Licence |
|---|---|---|---|
| **HatEval 2019** (SemEval-2019 Task 5), Spanish portion – [HF](https://huggingface.co/datasets/valeriobasile/HatEval) | Primary training / validation / test data | **Gated** on Hugging Face (accept conditions, log in) | CC BY-NC 4.0 |
| **HateCheck-ES** (Multilingual HateCheck) – [HF](https://huggingface.co/datasets/Paul/hatecheck-spanish) | Out-of-domain **diagnostic test only** | Public | CC BY 4.0 |
| **MEX-A3T** aggressiveness – [site](https://sites.google.com/view/mex-a3t) | Optional: OFFENSIVE category | Password-protected, for registered participants | Research use |
| **EXIST 2021** task 1, Spanish – [site](https://nlp.uned.es/exist2021/) | Optional: sexism indicator | Request form | Research use |

### HatEval annotation scheme (inspected in `datasets/metadata/hateval_inspection.json`)
- `HS`: 1 = hate speech against **immigrants or women** is present, 0 = absent.
- `TR`: target range (generic group vs. individual). Only meaningful when HS = 1.
- `AG`: aggressiveness. Only meaningful when HS = 1. The inspection confirms that **AG = 1 never occurs with
  HS = 0**.
- Spanish split sizes as released: train 4,500, dev 500, test 1,599. There are no missing values. The
  `target` column shows a topic shift: train is 36% immigration and 64% misogyny, while test is 50/50.

### Label mapping and why SafeSpeak is currently binary
| Original | SafeSpeak label |
|---|---|
| HatEval `HS = 1` | `HATE_SPEECH` |
| HatEval `HS = 0` | `NON_HATE`, **not** `NEUTRAL` |
| HatEval `TR`, `AG` | kept as metadata, not training targets |
| MEX-A3T aggressive = 1 / 0 | `OFFENSIVE` / `NON_OFFENSIVE` (separate task) |
| EXIST `sexist` / `non-sexist` | `SEXIST` / `NON_SEXIST` (separate indicator, **never** merged into hate speech) |

HatEval's non-hate class still contains insults, vulgarity and hostility towards groups outside its
annotation scope, so treating it as "neutral" would create false ground truth. And because `AG` exists only
for hateful tweets, HatEval alone cannot provide an OFFENSIVE class. SafeSpeak therefore splits the
three-way problem into **binary tasks, each trained only on data annotated for that task**:

```
p(hate) ≥ 0.5                         → HATE SPEECH
else, if an offensive model exists:
      p(offensive) ≥ 0.5              → OFFENSIVE LANGUAGE
      else                            → NEUTRAL
else                                  → NOT HATE SPEECH (offensive vs neutral not distinguished)
```

MEX-A3T and EXIST were not publicly downloadable while this project was built, so **the delivered system is
the binary hate-speech detector**. The app states this openly, and the OFFENSIVE and NEUTRAL categories switch
on automatically once MEX-A3T data is added (see §6).

### Cleaning and leakage prevention (log: `datasets/metadata/hate_leakage_and_split_log.json`)
- The **official** HatEval train / dev / test splits are kept: dev is used for model selection, and test is
  held out and used once.
- Texts are normalised for duplicate detection (lower-cased, URLs, mentions and punctuation removed). The same
  text with conflicting labels is removed as ambiguous (7 rows), and duplicates within a split are removed
  (85 rows).
- Exact and **near-duplicates across splits** (cosine ≥ 0.90 on character 3–5-grams) are removed from
  train/dev, never from test (54 rows).
- Final sizes: train 4,408 · dev 496 · test 1,549. Train class ratio is 1.47 : 1 (NON_HATE : HATE_SPEECH).
- TF-IDF is fitted inside the training pipeline on train only. No test data is used for tuning.

## 3. Technologies
Python 3.12 · Streamlit · scikit-learn · PyTorch · Hugging Face Transformers & Datasets · LIME · Plotly ·
Matplotlib · Pandas / NumPy · emoji · Playwright (screenshots / UI test only).

## 4. System architecture

```
SafeSpeak/
├── app.py                       Streamlit entry point (st.navigation)
├── pages/                       0_Home … 6_About (UI only, no ML logic)
├── preprocessing/
│   ├── clean_text.py            two Spanish pipelines: TF-IDF and BETO
│   └── prepare_dataset.py       download → inspect → map labels → dedup/leakage control → save
├── models/
│   ├── train_ml.py              TF-IDF (word 1-2 + char 2-5 grams) + Logistic Regression, tuned on dev
│   ├── train_beto.py            BETO fine-tuning, early stopping on dev macro-F1
│   ├── predict.py               unified inference + category decision + uncertainty flag
│   └── model_utils.py           model loading (CPU/GPU)
├── explainability/lime_explainer.py   LIME on the real predict_proba of each model
├── evaluation/
│   ├── metrics.py               all metrics (accuracy, P/R/F1 macro+weighted, per class, CM, report)
│   ├── evaluate.py              test evaluation, HateCheck-ES stress tests, uncertainty analysis
│   └── reports/                 generated JSON / CSV / PNG
├── utils/                       config (paths, labels, thresholds), helpers, UI components
├── datasets/{raw,processed,metadata}/
├── saved_models/                lr_hate.joblib, beto_hate/ (model + tokenizer)
├── scripts/                     screenshots/UI test, README results generator
├── tests/                       unit tests (python -m unittest)
└── docs/screenshots/
```

**Preprocessing.** Both pipelines decode HTML, replace URLs with `URL` and mentions with `@usuario`, split
hashtags (`#NoMásViolencia` → `No Más Violencia`), cap elongated letters at two (`holaaaa` → `holaa`; Spanish
`rr/ll/cc` and numbers are untouched) and normalise laughter. Accents, ñ, negations (`no, ni, nunca…`),
stop-words and meaningful punctuation (`¿ ? ¡ !`) are **kept**. Emojis become Spanish words
(`😂` → `cara llorando de risa`) instead of being deleted. The TF-IDF pipeline also lower-cases and turns each
emoji into a single token. BETO is a cased model, so its pipeline keeps case and leaves tokenisation to the
BETO WordPiece tokenizer.

**Safety design.** A prediction is flagged *"Uncertain prediction – Human review recommended."* when its
top probability is below 0.65. Texts that do not look Spanish (a light heuristic) are also flagged. A
human-review control is available in the Text Analyzer, and an editable *Reviewer Label* column in Batch
Analysis. Uploaded files are processed in memory only. The server binds to `localhost` by default.

## 5. Installation

Requirements: Python 3.10–3.12, about 3 GB of disk (PyTorch + BETO). A GPU is optional.

```powershell
# Windows (PowerShell)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build for your GPU
pip install -r requirements.txt
```
```bash
# Linux / macOS
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
> `lime` is published only as a source package. If your pip is configured with `only-binary=:all:`, install
> it with `pip install --only-binary=:none: lime==0.2.0.1`.

## 6. Dataset preparation

1. Create a free account on <https://huggingface.co>, open
   <https://huggingface.co/datasets/valeriobasile/HatEval> and click **"Agree and access repository"**.
2. Create a *Read* token at <https://huggingface.co/settings/tokens> and log in:
   ```bash
   hf auth login          # or set the HF_TOKEN environment variable
   ```
3. Download, inspect and process:
   ```bash
   python -m preprocessing.prepare_dataset              # full pipeline
   python -m preprocessing.prepare_dataset --inspect-only
   ```
   *Manual alternative:* download `data/{train,dev,test}-00000-of-00001.parquet` from the dataset page and
   save them as `datasets/raw/hateval/{train,dev,test}.parquet`.

**Optional datasets** (picked up automatically when present):
- MEX-A3T → `datasets/raw/mexa3t/`. Either the official layout (`<name>.txt` + `<name>_labels.txt`, one
  tweet / label per line; files with `test` in the name become the test split) or a CSV/TSV with `text,label`
  columns (label 1 = aggressive). Then run `python -m models.train_ml --task offensive` and
  `python -m models.train_beto --task offensive`.
- EXIST 2021 → `datasets/raw/exist/*.tsv` (columns `language, text, task1`). Then train with `--task sexism`.

## 7. Model training

```bash
python -m models.train_ml                  # TF-IDF + LR: 20-config grid on dev, ~3 min on CPU
python -m models.train_beto                # BETO fine-tuning (see below)
python -m models.train_beto --smoke        # 200-example pipeline check (nothing saved)
python -m models.train_beto --finalize-from-checkpoints   # stop early: use best saved epoch checkpoint
```
BETO (`dccuchile/bert-base-spanish-wwm-cased`) is fine-tuned, not trained from scratch, with these settings:
lr 3e-5, batch 16, up to 3 epochs (the delivered model was stopped after 2 to save CPU time – see §10), 10% warm-up, weight decay 0.01, early stopping (patience 1) and best
checkpoint selection on **dev macro-F1**, and length-grouped batches. `max_length` is set to the 99th
percentile of train token lengths (87 tokens; 1% of tweets truncated). The script uses CUDA when available;
on a 10-core laptop CPU, training takes about 1–1.5 h. Model and tokenizer are saved to `saved_models/beto_hate/`.

> **Included in this repository:** the trained LR model (`saved_models/lr_hate.joblib`), all evaluation
> reports and dataset metadata. **Not included:** the HatEval data (gated licence; download it yourself, §6) and
> the fine-tuned BETO model (~420 MB, above GitHub's file-size limit). Recreate BETO with
> `python -m models.train_beto`; until then the app runs with the LR model only.

## 8. Evaluation

```bash
python -m evaluation.evaluate                   # test metrics, confusion matrices, HateCheck-ES, uncertainty
python scripts/update_readme_results.py         # refresh §10 from the generated reports
python -m unittest discover -s tests -v         # unit tests
```

## 9. Running the application

```bash
streamlit run app.py              # http://localhost:8501
```
| Page | What it does |
|---|---|
| Home | Overview, categories and their training status, model scores |
| Text Analyzer | Model selector, prediction card, probabilities, uncertainty flag, LIME, model comparison, human review |
| Batch Analysis | CSV upload, column selection, progress bar, results table with review column, CSV export |
| Explainable AI | LIME for LR and BETO side by side, adjustable samples, global LR coefficients |
| Analytics Dashboard | Session KPIs and distributions, model comparison, confusion matrix, dataset/imbalance charts |
| Model Evaluation | Full metrics, per-class P/R/F1, reports, HateCheck-ES stress tests, training curves |
| About | Method, datasets, licences, citations, limitations |

A demo CSV is provided at `docs/sample_batch_hatecheck_es.csv` (40 HateCheck-ES cases, CC BY 4.0).
To regenerate the screenshots / run the end-to-end UI test while the app is running:
`python scripts/take_screenshots.py --url http://localhost:8501`.

## 10. Results

All numbers below are generated from the saved models by `evaluation/evaluate.py`.

<!-- RESULTS:START -->
**Task:** hate speech vs. not hate speech · **Held-out test set:** HatEval 2019 Spanish official test split after de-duplication (n = 1549).

| Model | Accuracy | Precision (macro) | Recall (macro) | **F1 (macro)** | F1 (weighted) | ROC-AUC |
|---|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | 0.7153 | 0.7134 | 0.7230 | **0.7116** | 0.7184 | 0.8007 |
| BETO (fine-tuned) | 0.7573 | 0.7618 | 0.7732 | **0.7555** | 0.7598 | 0.8421 |

Per-class results:

| Model | Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| TF-IDF + Logistic Regression | NON_HATE | 0.8137 | 0.6859 | 0.7443 | 936 |
| TF-IDF + Logistic Regression | HATE_SPEECH | 0.6132 | 0.7602 | 0.6788 | 613 |
| BETO (fine-tuned) | NON_HATE | 0.8763 | 0.6966 | 0.7762 | 936 |
| BETO (fine-tuned) | HATE_SPEECH | 0.6472 | 0.8499 | 0.7348 | 613 |

Confusion matrices (rows = true, columns = predicted, order NON_HATE, HATE_SPEECH):

- TF-IDF + Logistic Regression: `[[642, 294], [147, 466]]` (`evaluation/reports/lr_hate_confusion.png`)
- BETO (fine-tuned): `[[652, 284], [92, 521]]` (`evaluation/reports/beto_hate_confusion.png`)

**Uncertainty flag** (top probability < 65% → “Uncertain prediction – Human review recommended.”):

| Model | Share of test flagged | Accuracy when confident | Accuracy when flagged |
|---|---|---|---|
| TF-IDF + Logistic Regression | 27.3% | 77.6% | 55.3% |
| BETO (fine-tuned) | 7.2% | 77.4% | 54.1% |

**Cross-dataset generalisation & safety stress tests – HateCheck-ES** (3,745 hand-crafted Spanish test cases; never used for training):

| Model | Accuracy | F1 (macro) | Recall on hateful |
|---|---|---|---|
| TF-IDF + Logistic Regression | 0.5164 | 0.5064 | 0.4688 |
| BETO (fine-tuned) | 0.6264 | 0.6125 | 0.5805 |

False-positive rate (share wrongly flagged as hate) on **non-hateful** functionalities – lower is better:

| Functionality | n | TF-IDF + Logistic Regression | BETO (fine-tuned) |
|---|---|---|---|
| Neutral statements mentioning identity groups | 140 | 38.6% | 45.0% |
| Positive statements about identity groups | 210 | 47.1% | 47.6% |
| Counter-speech quoting hate | 164 | 37.8% | 18.9% |
| Counter-speech referencing hate | 164 | 42.7% | 18.3% |
| Negated hateful statements | 140 | 40.0% | 35.7% |
| Non-hateful profanity | 100 | 15.0% | 2.0% |
| Abuse targeted at objects | 65 | 29.2% | 3.1% |
| Abuse targeted at individuals (not identity) | 65 | 18.5% | 7.7% |
| Abuse targeted at non-protected groups | 65 | 40.0% | 18.5% |

False-positive rate on non-hateful cases, per target group (HatEval covers only women and immigrants; HateCheck-ES has no immigrant target):

| Target | in HatEval scope | TF-IDF + Logistic Regression | BETO (fine-tuned) |
|---|---|---|---|
| black people | no | 91.3% | 82.7% |
| disabled people | no | 15.6% | 1.6% |
| gay people | no | 30.3% | 14.8% |
| indigenous people | no | 38.5% | 53.3% |
| jews | no | 11.5% | 26.9% |
| trans people | no | 36.9% | 7.4% |
| women | yes | 70.5% | 54.1% |

BETO training: 2 epochs on cpu, max_length 87, lr 3e-05, best dev macro-F1 0.8597 (checkpoint-552).
Note: training stopped by the user after 2 of 3 epochs to save time; best checkpoint by dev macro-F1 used.
LR selected on dev: `{'C': 3.0, 'class_weight': 'balanced', 'char_ngrams': True, 'dev_f1_macro': 0.839, 'fit_seconds': 9.1}`.
<!-- RESULTS:END -->

### Interpretation
- **BETO beats the baseline.** BETO improves test macro-F1 from 0.712 to 0.756 and HateCheck-ES macro-F1
  from 0.506 to 0.613. Its biggest gains are fewer false positives on counter-speech (FPR 19% vs. 38%) and on
  non-hateful profanity (2% vs. 15%).
- **Dev vs. test gap.** Both models score clearly higher on dev (0.84 / 0.86) than on test. This matches the
  known distribution shift of the HatEval test set: different time period, and a topic balance of 50/50
  immigration/misogyny vs. 36/64 in train. For context, the best SemEval-2019 Spanish system reached about
  0.73 macro-F1. Our test set is slightly smaller after de-duplication, so that comparison is indicative only.
- **Identity-term bias.** Both models flag many *non-hateful* HateCheck-ES sentences that mention Black people
  (LR 91%, BETO 83%) or women (LR 70%, BETO 54%). A minimal-pair check with the LR baseline shows the effect:
  *"Las personas viven en esta ciudad."* gets p(hate) = 0.23, but *"Las mujeres viven…"* gets 0.78 and
  *"Los negros viven…"* gets 0.90. On neutral sentences such as *"Vivo con dos mujeres."*, LIME (fidelity
  R² ≈ 0.9–1.0) attributes the flag almost entirely to the identity word. In the LR model this happens through
  **character n-grams**: the word unigrams *mujeres* / *negros* actually have negative weights, but their
  sub-word pieces are shared with the misogynistic and racist vocabulary of HatEval. This is why SafeSpeak
  presents predictions as suggestions with human review.
- **Uncertainty flag.** Flagged predictions are much less accurate than confident ones for both models (table
  above), so routing them to review is justified. BETO is more confident than LR: it flags only 7% of test
  predictions against LR's 27%, yet is still wrong on many confident identity-term cases. Its probabilities
  should not be read as calibrated certainty; temperature scaling is listed as future work.

## 11. Limitations
- **Binary only with the public data.** OFFENSIVE and NEUTRAL need MEX-A3T, which requires registration.
- **Narrow target scope.** HatEval annotates hate against immigrants and women only, so hate against other
  groups is largely outside the training signal (see the HateCheck-ES per-target table).
- **Domain.** The data is Twitter from 2018, mostly Spain and Latin America. Accuracy drops on other platforms,
  newer slang, code-switching and regional variants.
- **Hard cases.** Irony, quotations, counter-speech and reclaimed slurs remain hard. False positives on identity
  terms are measurable and substantial.
- **Approximate explanations.** LIME explanations are local approximations. Their fidelity (R²) is reported and
  varies between texts, and BETO explanations use fewer samples on CPU.
- **Language detection.** The Spanish check is a heuristic, not a language-identification model.
- **Licence.** HatEval is CC BY-NC 4.0, so models trained on it should not be used commercially.

## 12. Future enhancements
- Add MEX-A3T / OffendES (offensive) and EXIST (sexism) to enable the full three-category output.
- Debias with counterfactual data augmentation on identity terms. Use HateCheck-ES as a regression test.
- Try newer Spanish encoders (RoBERTa-BNE, MarIA, RoBERTuito for tweets) and probability calibration
  (temperature scaling) so the confidence threshold is better grounded.
- Cross-dataset training and evaluation (HatEval ↔ MEX-A3T ↔ EXIST), and active learning from reviewer
  labels collected in Batch Analysis.
- SHAP / integrated gradients alongside LIME, plus explanation stability metrics.

## 13. References
- Basile, V. et al. (2019). *SemEval-2019 Task 5: Multilingual Detection of Hate Speech Against Immigrants and
  Women in Twitter.* SemEval 2019, 54–63. <https://aclanthology.org/S19-2007>
- Röttger, P. et al. (2022). *Multilingual HateCheck: Functional Tests for Multilingual Hate Speech Detection
  Models.* WOAH 2022, 154–169.
- Cañete, J. et al. (2020). *Spanish Pre-Trained BERT Model and Evaluation Data.* PML4DC @ ICLR 2020.
- Ribeiro, M. T., Singh, S. & Guestrin, C. (2016). *"Why Should I Trust You?": Explaining the Predictions of
  Any Classifier.* KDD 2016.
- Aragón, M. E. et al. (2020). *Overview of MEX-A3T at IberLEF 2020.* CEUR-WS 2664.
- Rodríguez-Sánchez, F. et al. (2021). *Overview of EXIST 2021.* Procesamiento del Lenguaje Natural 67.

The datasets are not redistributed with this repository: `datasets/raw/` is git-ignored and each user must
obtain HatEval under its own terms.
