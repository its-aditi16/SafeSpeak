import html

import plotly.graph_objects as go
import streamlit as st

from explainability.lime_explainer import DEFAULT_SAMPLES, explain, highlight_html
from models.model_utils import available_models
from utils import config
from utils.helpers import get_splits, load_json
from utils.ui import category_pill, contribution_chart, page_header, style_fig

page_header("🧠 Explainable AI",
            "Local explanations (LIME) for individual texts, for both models side by side, plus the global "
            "view of what the linear baseline has learned.")

st.markdown(
    "<div class='ss-note'><b>How LIME works.</b> The text is perturbed many times by removing random words. Each "
    "variant is sent through the <i>real trained model</i>; a weighted linear model is then fitted to those outputs. "
    "Its coefficients are the word contributions. The R² fidelity tells you how well that simple surrogate mimics "
    "the model around this text. Explanations are <b>approximations</b> of model behaviour – not evidence of the "
    "author's intent.</div>", unsafe_allow_html=True)

models = available_models("hate")
if not models:
    st.error("No trained model found – see README.")
    st.stop()

tab_local, tab_global = st.tabs(["🔍 Explain a text", "🌍 Global view (Logistic Regression)"])

with tab_local:
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        if st.button("🎲 Load a random tweet from the held-out HatEval test set", key="xai_random"):
            te = get_splits("hate")["test"]
            st.session_state["xai_text"] = te.sample(1)["text"].iloc[0]
        text = st.text_area("Spanish text", key="xai_text", height=120,
                            placeholder="Escribe un mensaje en español…")
    with c2:
        chosen = st.multiselect("Models to explain", models, default=models, key="xai_models",
                                format_func=lambda k: config.MODEL_KEYS[k])
        nfeat = st.slider("Words to show", 4, 20, 10, key="xai_nfeat")
        s_lr = st.slider("LIME samples – LR", 500, 5000, DEFAULT_SAMPLES["lr"], 500, key="xai_slr")
        s_beto = st.slider("LIME samples – BETO", 100, 2000, DEFAULT_SAMPLES["beto"], 100, key="xai_sbeto",
                           disabled="beto" not in models)
        go_btn = st.button("Explain", type="primary", width="stretch", key="xai_go")

    if go_btn:
        if not text.strip():
            st.warning("Please enter some text.")
        else:
            res = {}
            for m in chosen:
                with st.spinner(f"Explaining with {config.MODEL_KEYS[m]}…"):
                    res[m] = explain(text, m, "hate", num_features=nfeat,
                                     num_samples=s_lr if m == "lr" else s_beto)
            st.session_state["xai_res"] = (text, res)

    if st.session_state.get("xai_res"):
        text0, res = st.session_state["xai_res"]
        cols = st.columns(len(res)) if res else []
        for col, (m, e) in zip(cols, res.items()):
            with col:
                p = e.class_probabilities["HATE_SPEECH"]
                cat = "HATE_SPEECH" if p >= 0.5 else "NON_HATE"
                st.markdown(f"#### {config.MODEL_KEYS[m]}")
                st.markdown(f"{category_pill(cat)} &nbsp; P(hate) = **{p:.1%}** &nbsp; · &nbsp; "
                            f"fidelity R² = **{e.fidelity_r2:.2f}**", unsafe_allow_html=True)
                if max(p, 1 - p) < config.UNCERTAINTY_THRESHOLD:
                    st.markdown(f"<div class='ss-warn'>⚠️ {config.UNCERTAIN_MESSAGE}</div>", unsafe_allow_html=True)
                st.markdown(f"<div class='ss-explain-text'>{highlight_html(text0, e.contributions)}</div>",
                            unsafe_allow_html=True)
                st.plotly_chart(contribution_chart(e.contributions, e.explained_class), width="stretch",
                                config={"displayModeBar": False}, key=f"xai_chart_{m}")
                st.caption(html.escape(e.summary()))
        if len(res) == 2:
            a, b = (dict(r.contributions) for r in res.values())
            shared = sorted(set(a) & set(b), key=lambda w: -abs(a[w]) - abs(b[w]))
            agree = [w for w in shared if (a[w] > 0) == (b[w] > 0)]
            st.markdown(f"<div class='ss-note'>Both models' top-{nfeat} lists share <b>{len(shared)}</b> words; "
                        f"<b>{len(agree)}</b> of them push in the same direction"
                        f"{': ' + ', '.join('«' + html.escape(w) + '»' for w in agree[:8]) if agree else ''}.</div>",
                        unsafe_allow_html=True)

with tab_global:
    top = load_json(config.REPORTS_DIR / "lr_hate_top_features.json")
    if not top:
        st.info("Train the Logistic Regression model to see its global feature weights.")
    else:
        st.markdown("The baseline is linear, so its learned coefficients are an exact global explanation: the "
                    "n-grams (words and character n-grams) with the largest weights towards each class. "
                    "Character n-grams are shown with their spaces, e.g. ` sud`.")
        g1, g2 = st.columns(2)
        for col, cls, color in ((g1, "HATE_SPEECH", config.DIVERGING["towards"]),
                                (g2, "NON_HATE", config.DIVERGING["away"])):
            items = top[cls][:20][::-1]
            fig = go.Figure(go.Bar(
                x=[abs(i["weight"]) for i in items], y=[repr(i["feature"].split("__", 1)[-1]) for i in items],
                orientation="h", marker=dict(color=color, line=dict(color="white", width=2)),
                hovertemplate="%{y}: |w| = %{x:.3f}<extra></extra>"))
            title = config.CATEGORIES[cls]["title"]
            col.plotly_chart(style_fig(fig, 620, f"Strongest features → {title}"), width="stretch",
                             config={"displayModeBar": False}, key=f"glob_{cls}")
        st.caption("Features prefixed `word__` / `char__` in the model; prefixes removed for display. Global "
                   "weights reflect the training data (HatEval: hate against immigrants and women) and its biases.")
