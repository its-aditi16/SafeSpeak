import streamlit as st

from models.model_utils import available_models
from utils import config
from utils.helpers import load_json
from utils.ui import card, category_pill, kpi

st.markdown(
    f"""
<div class="ss-hero">
  <div class="ss-tag">🇪🇸 Spanish-only · NLP · Explainable AI</div>
  <h1>🛡️ {config.APP_NAME}</h1>
  <p style="font-size:1.25rem;font-weight:600;color:#fff">{config.TAGLINE}</p>
  <p>SafeSpeak analyses Spanish social-media text, flags potential hate speech and explains every
  prediction with LIME, so that human moderators can review content faster and more consistently.</p>
</div>
""",
    unsafe_allow_html=True,
)

c1, c2, c3 = st.columns([1, 1, 2])
with c1:
    if st.button("🔎 Start text analysis", type="primary", width="stretch"):
        st.switch_page("pages/1_Text_Analyzer.py")
with c2:
    if st.button("📄 Analyse a CSV file", width="stretch"):
        st.switch_page("pages/2_Batch_Analysis.py")

st.markdown("### What SafeSpeak does")
cols = st.columns(4)
items = [
    ("🔎 Classifies", "Real-time classification of Spanish text with a TF-IDF + Logistic Regression baseline and a fine-tuned BETO transformer."),
    ("🧠 Explains", "LIME highlights the words that pushed the model towards or away from a category, with a fidelity score."),
    ("📄 Scales", "Batch analysis of CSV files with confidence scores, review flags and CSV export."),
    ("🧪 Evaluates", "Held-out test metrics, confusion matrices and stress tests for identity terms, negation and counter-speech."),
]
for col, (t, b) in zip(cols, items):
    col.markdown(card(t, b), unsafe_allow_html=True)

st.markdown("### Classification categories")
off_ready = bool(available_models("offensive"))
cats = st.columns(3)
status = {
    "HATE_SPEECH": "Trained on HatEval 2019 (Spanish)" if available_models("hate") else "Not trained yet",
    "OFFENSIVE": "Trained on MEX-A3T" if off_ready else "Not available – needs MEX-A3T data (registration required)",
    "NEUTRAL": "Available together with the offensive model" if off_ready
               else "Not separable yet – HatEval's non-hate class is not 'neutral'",
}
for col, cat in zip(cats, ["HATE_SPEECH", "OFFENSIVE", "NEUTRAL"]):
    c = config.CATEGORIES[cat]
    col.markdown(
        f"<div class='ss-card' style='border-top:4px solid {c['color']}'>{category_pill(cat)}"
        f"<p style='margin-top:.6rem'>{c['definition']}</p>"
        f"<p style='margin-top:.6rem;font-size:.8rem;color:#33475F'><b>Status:</b> {status[cat]}</p></div>",
        unsafe_allow_html=True,
    )
if not off_ready:
    st.markdown(
        "<div class='ss-note' style='margin-top:.8rem'>ℹ️ With the currently available data SafeSpeak runs as a "
        "<b>binary</b> detector: <b>Hate Speech</b> vs <b>Not Hate Speech</b>. HatEval's non-hate class still "
        "contains insults and vulgar language, so SafeSpeak does not pretend to separate offensive from neutral "
        "content until a dataset annotated for offensiveness (MEX-A3T) is added.</div>",
        unsafe_allow_html=True,
    )

st.markdown("### Models")
mcols = st.columns(3)
for col, key in zip(mcols[:2], ["lr", "beto"]):
    m = load_json(config.metrics_path(key, "hate", "test"))
    if m:
        col.markdown(kpi(config.MODEL_KEYS[key], f"{m['f1_macro']:.3f}",
                         f"macro-F1 on held-out HatEval-es test (n={m['n_samples']})"), unsafe_allow_html=True)
    else:
        col.markdown(kpi(config.MODEL_KEYS[key], "—", "not trained yet"), unsafe_allow_html=True)
mcols[2].markdown(kpi("Supported language", "Español", "Spanish text only – no translation"), unsafe_allow_html=True)

st.markdown(
    "<div class='ss-note' style='margin-top:1.2rem'>⚖️ <b>Responsible use.</b> SafeSpeak is an assistive tool, not an "
    "automatic censorship system. Predictions are suggestions that can be wrong – especially for irony, quotations, "
    "counter-speech and reclaimed language – and never prove harmful intent. Low-confidence predictions are flagged "
    "for human review. Uploaded content is processed in memory and not stored.</div>",
    unsafe_allow_html=True,
)
