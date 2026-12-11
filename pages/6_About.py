import streamlit as st

from utils import config
from utils.helpers import load_json
from utils.ui import page_header

page_header("ℹ️ About SafeSpeak", config.TAGLINE)

st.markdown("""
**SafeSpeak** is a Spanish-language hate-speech and offensive-language detection system that combines a
traditional machine-learning baseline, a fine-tuned Spanish transformer and explainable AI. It was built as an
academic NLP project and is intended as an **assistive** tool for human content moderators.

#### Problem
Spanish-speaking online communities produce large volumes of content every day; some of it contains hate speech,
discriminatory expressions or abusive language. Reviewing everything manually is slow and inconsistent. SafeSpeak
prioritises potentially harmful content and explains its reasoning so that people can make the final decision.

#### Pipeline
1. **Data** – HatEval 2019 (Spanish) loaded from the official Hugging Face release; labels preserved and mapped
   only where the annotation supports it; duplicates, conflicting labels and near-duplicates across splits removed.
2. **Preprocessing** – separate pipelines for TF-IDF and BETO; accents, negations, punctuation and emojis kept.
3. **Models** – TF-IDF (word 1–2-grams + char 2–5-grams) + Logistic Regression (tuned on dev), and BETO
   (`dccuchile/bert-base-spanish-wwm-cased`) fine-tuned with early stopping on dev macro-F1.
4. **Evaluation** – held-out official test set, plus HateCheck-ES as an out-of-domain stress test.
5. **Explainability** – LIME on the real prediction function of each model; global coefficients for LR.
""")

st.markdown("#### Label design – why SafeSpeak may run as a binary system")
st.markdown("""
HatEval annotates **hate speech against immigrants and women** (`HS`), plus target range (`TR`) and
aggressiveness (`AG`) *only for hateful tweets*. Its `HS = 0` class is **not neutral**: it includes insults,
vulgarity and hostility towards other targets. Mapping it to NEUTRAL would create false ground truth.
SafeSpeak therefore trains each category only on data annotated for it:

| Category | Source | Status |
|---|---|---|
| Hate speech | HatEval 2019 `HS` | trained |
| Offensive language | MEX-A3T aggressiveness (registration required) | enabled automatically when the data is added |
| Neutral | not hate **and** not offensive | requires the offensive model |
| Sexism (extra indicator) | EXIST 2021 task 1 (request form) | optional, never merged into hate speech |
""")

st.markdown("#### Datasets, licences and citations")
cards = load_json(config.METADATA_DIR / "dataset_cards.json") or {}
for name, c in cards.items():
    with st.expander(f"{name} – {c.get('license', '')}"):
        st.markdown(f"**{c['name']}**  \n{c['url']}  \n**Access:** {c.get('access', '')}")
        st.markdown(f"**Citation:** {c['citation']}")
        if "label_mapping" in c:
            st.json(c["label_mapping"])
        for k in ("usage", "note"):
            if k in c:
                st.caption(c[k])

st.markdown("#### Limitations & responsible use")
st.markdown("""
- Predictions are **suggestions**, not proof of harmful intent; probabilities are not guarantees of correctness.
- HatEval covers two target groups (immigrants, women); hate against other groups is out of its annotation scope.
- Models trained on tweets may misread irony, quotations, counter-speech, reclaimed slurs and regional variants.
- Identity terms can trigger false positives – measured on the HateCheck-ES stress tests (Model Evaluation page).
- LIME explanations are local approximations; check the fidelity score.
- SafeSpeak never deletes or censors content and does not store uploaded text beyond the browser session.
""")
st.caption("Pretrained model: BETO – Cañete et al. (2020), 'Spanish Pre-Trained BERT Model and Evaluation Data', "
           "PML4DC @ ICLR 2020. LIME – Ribeiro, Singh & Guestrin (2016), KDD.")
