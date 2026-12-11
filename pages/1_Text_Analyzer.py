import html

import streamlit as st

from explainability.lime_explainer import DEFAULT_SAMPLES, explain, highlight_html
from models.model_utils import available_models
from models.predict import SafeSpeakPredictor
from utils import config
from utils.ui import (category_pill, contribution_chart, model_selector, page_header, probability_bars,
                      record_predictions)

page_header("🔎 Text Analyzer", "Analyse a Spanish message, see class probabilities and why the model decided so.")


@st.cache_resource(show_spinner="Loading model…")
def get_predictor(model_key: str) -> SafeSpeakPredictor:
    return SafeSpeakPredictor(model_key)


EXAMPLES = {
    "— choose an example or type your own —": "",
    "Respectful statement": "Las personas merecen respeto independientemente de su origen.",
    "Counter-speech": "Decir que los inmigrantes son delincuentes es racismo y hay que denunciarlo.",
    "Negation": "No pienso que las mujeres sean inferiores a nadie.",
}

left, right = st.columns([3, 2], gap="large")
with left:
    ex = st.selectbox("Examples", list(EXAMPLES), key="ta_example")
    if ex and EXAMPLES[ex] and st.session_state.get("ta_last_example") != ex:
        st.session_state["ta_text"] = EXAMPLES[ex]
        st.session_state["ta_last_example"] = ex
    text = st.text_area("Spanish text", key="ta_text", height=140, max_chars=2000,
                        placeholder="Escribe aquí un mensaje en español…")
with right:
    model_key = model_selector("ta_model", "BETO is usually more accurate; LR is faster and fully transparent.")
    do_explain = st.toggle("Generate LIME explanation", value=True, key="ta_explain")
    samples = st.slider("LIME perturbation samples", 100, 3000,
                        DEFAULT_SAMPLES.get(model_key or "lr", 500), step=100, key="ta_samples",
                        help="More samples = more stable explanation, but slower (BETO on CPU ≈ 1–2 s per 100).")
    compare = st.toggle("Also show the other model's prediction", value=False, key="ta_compare",
                        disabled=len(available_models("hate")) < 2)
    analyze = st.button("Analyze text", type="primary", width="stretch", disabled=model_key is None)

if analyze:
    if not text.strip():
        st.warning("Please enter some Spanish text first.")
    else:
        pred = get_predictor(model_key).predict([text])[0]
        record_predictions([pred], "Text Analyzer")
        st.session_state["ta_counter"] = st.session_state.get("ta_counter", 0) + 1
        result = {"id": f"ta-{st.session_state['ta_counter']}", "pred": pred, "model_key": model_key,
                  "explanation": None, "other": None}
        if compare:
            other = [m for m in available_models("hate") if m != model_key][0]
            result["other"] = (other, get_predictor(other).predict([text])[0])
        if do_explain:
            with st.spinner(f"Running LIME ({samples} perturbations of the text through the real model)…"):
                result["explanation"] = explain(text, model_key, "hate", num_features=12, num_samples=samples)
        st.session_state["ta_result"] = result
        st.session_state.pop("ta_review", None)

res = st.session_state.get("ta_result")
if res:
    pred = res["pred"]
    cat = config.CATEGORIES[pred.category]
    st.markdown("---")
    c1, c2 = st.columns([2, 3], gap="large")
    with c1:
        st.markdown(
            f"<div class='ss-result' style='border-left:6px solid {cat['color']}'>"
            f"<div style='color:#5B6B82;font-size:.8rem;font-weight:600'>PREDICTED CATEGORY</div>"
            f"<div class='cat'>{cat['icon']} {cat['title']}</div>"
            f"<div style='margin:.4rem 0 .6rem 0'>{category_pill(pred.category)}</div>"
            f"<div style='color:#33475F'><b>Confidence:</b> {pred.confidence:.1%} "
            f"<span style='color:#5B6B82'>(model probability, not a guarantee)</span></div>"
            f"<div style='color:#33475F'><b>Model:</b> {html.escape(pred.model)}</div>"
            f"<div style='color:#5B6B82;font-size:.85rem;margin-top:.5rem'>{cat['definition']}</div></div>",
            unsafe_allow_html=True,
        )
        if pred.uncertain:
            st.markdown(f"<div class='ss-warn' style='margin-top:.8rem'>⚠️ {config.UNCERTAIN_MESSAGE}</div>",
                        unsafe_allow_html=True)
        if pred.language != "es":
            st.markdown("<div class='ss-warn' style='margin-top:.8rem'>🌐 This text may not be Spanish. "
                        "SafeSpeak is trained on Spanish only, so this prediction is out of scope.</div>",
                        unsafe_allow_html=True)
        if res["other"]:
            ok, op = res["other"]
            agree = "agree ✅" if op.category == pred.category else "disagree ⚠️ – human review recommended"
            st.markdown(f"<div class='ss-note' style='margin-top:.8rem'><b>{config.MODEL_KEYS[ok]}</b>: "
                        f"{category_pill(op.category)} {op.confidence:.1%} — models {agree}</div>",
                        unsafe_allow_html=True)
    with c2:
        hate_p = pred.task_probabilities["hate"]
        st.plotly_chart(probability_bars(hate_p, "Hate-speech model probabilities"), width="stretch",
                        config={"displayModeBar": False})
        for task in ("offensive", "sexism"):
            if task in pred.task_probabilities:
                st.plotly_chart(probability_bars(pred.task_probabilities[task], f"{task.title()} model"),
                                width="stretch", config={"displayModeBar": False})

    st.markdown("#### Human review")
    review = st.radio("Reviewer decision (kept only for this session)",
                      ["Not reviewed", "Agree with model", "Disagree – not harmful", "Disagree – harmful"],
                      horizontal=True, key="ta_review")
    reviews = st.session_state.setdefault("reviews", {})
    if review != "Not reviewed":
        reviews[res["id"]] = {"category": pred.category, "decision": review}
        st.caption("Decision recorded for this session (see Analytics Dashboard).")
    else:
        reviews.pop(res["id"], None)

    exp = res["explanation"]
    if exp:
        st.markdown("### 🧠 Why this prediction? (LIME)")
        st.markdown(
            f"<div class='ss-explain-text'>{highlight_html(pred.text, exp.contributions)}</div>",
            unsafe_allow_html=True,
        )
        st.caption("Red words increase the predicted probability of Hate Speech; blue words decrease it. "
                   "Hover a word to see its weight.")
        e1, e2 = st.columns([3, 2], gap="large")
        with e1:
            st.plotly_chart(contribution_chart(exp.contributions, exp.explained_class), width="stretch",
                            config={"displayModeBar": False})
        with e2:
            st.markdown(f"<div class='ss-card'><h4>Explanation summary</h4><p>{html.escape(exp.summary())}</p>"
                        f"<p style='margin-top:.6rem'><b>Perturbation samples:</b> {exp.num_samples}<br>"
                        f"<b>Surrogate intercept:</b> {exp.intercept:.3f}<br>"
                        f"<b>Surrogate local prediction:</b> {exp.local_prediction:.3f}</p></div>",
                        unsafe_allow_html=True)
            st.markdown("<div class='ss-note' style='margin-top:.8rem'>LIME fits a simple linear model around this "
                        "single text by removing words and observing how the real model's output changes. It is an "
                        "<b>approximation of model behaviour</b>, not proof of harmful intent.</div>",
                        unsafe_allow_html=True)
