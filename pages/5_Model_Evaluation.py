import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import config
from utils.helpers import load_json
from utils.ui import confusion_heatmap, page_header, style_fig

page_header("🧪 Model Evaluation",
            "Every number on this page is computed from the saved models' predictions on data they never saw "
            "during training or model selection.")

task = st.selectbox("Task", [t for t in config.TASKS if any(
    config.metrics_path(m, t, "test").exists() for m in ("lr", "beto"))] or ["hate"],
    format_func=lambda t: f"{t} – {config.TASKS[t]['description']}", key="ev_task")
mets = {m: load_json(config.metrics_path(m, task, "test")) for m in ("lr", "beto")}
mets = {m: v for m, v in mets.items() if v}
if not mets:
    st.info("No evaluation reports found. Run `python -m models.train_ml`, `python -m models.train_beto` and "
            "`python -m evaluation.evaluate`.")
    st.stop()
if "beto" not in mets:
    st.markdown("<div class='ss-warn'>BETO has not been fine-tuned yet (`python -m models.train_beto`). "
                "Only the baseline is shown.</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------- summary table
st.markdown("### Held-out test performance")
rows = []
for m, v in mets.items():
    rows.append({"Model": config.MODEL_KEYS[m], "n": v["n_samples"], "Accuracy": v["accuracy"],
                 "Precision (macro)": v["precision_macro"], "Recall (macro)": v["recall_macro"],
                 "F1 (macro)": v["f1_macro"], "F1 (weighted)": v["f1_weighted"], "ROC-AUC": v.get("roc_auc")})
st.dataframe(pd.DataFrame(rows).round(4), width="stretch", hide_index=True)
st.caption("Macro-F1 is the primary metric: it weights both classes equally, so a model cannot score well by "
           "favouring the majority class.")

# ---------------------------------------------------------------- per class
labels = next(iter(mets.values()))["labels"]
fig = go.Figure()
for m, v in mets.items():
    xs = [f"{config.CATEGORIES.get(l, {}).get('title', l)} · {k}" for l in labels for k in ("Precision", "Recall", "F1")]
    ys = [v["per_class"][l][k] for l in labels for k in ("precision", "recall", "f1")]
    fig.add_bar(name=config.MODEL_KEYS[m], x=xs, y=ys, text=[f"{y:.3f}" for y in ys], textposition="outside",
                textfont=dict(color=config.TEXT_PRIMARY, size=10),
                marker=dict(color=config.MODEL_COLORS[m], line=dict(color="white", width=2)),
                hovertemplate=config.MODEL_KEYS[m] + " · %{x}: %{y:.4f}<extra></extra>")
fig.update_yaxes(range=[0, 1.1])
st.plotly_chart(style_fig(fig, 380, "Per-class precision, recall and F1"), width="stretch",
                config={"displayModeBar": False})

cols = st.columns(len(mets))
for col, (m, v) in zip(cols, mets.items()):
    with col:
        st.plotly_chart(confusion_heatmap(v["confusion_matrix"], v["labels"], f"{config.MODEL_KEYS[m]} – test"),
                        width="stretch", config={"displayModeBar": False}, key=f"cm_{m}")
        with st.expander("Classification report"):
            st.code(v["classification_report"])
        ua = v.get("uncertainty_analysis")
        if ua:
            st.markdown(f"**Uncertainty (threshold {ua['threshold']:.0%})** – {ua['share_uncertain']:.1%} of test "
                        f"predictions flagged for review · accuracy confident: "
                        f"{(ua['accuracy_confident'] or 0):.1%} · accuracy flagged: "
                        f"{(ua['accuracy_uncertain'] or 0):.1%}")

# ---------------------------------------------------------------- HateCheck
if task == "hate":
    hcs = {m: load_json(config.REPORTS_DIR / f"{m}_hate_hatecheck_metrics.json") for m in mets}
    hcs = {m: v for m, v in hcs.items() if v}
    if hcs:
        st.markdown("### Cross-dataset generalisation & safety stress tests (HateCheck-ES)")
        st.markdown("<div class='ss-note'>HateCheck-ES is a different dataset of hand-crafted Spanish test cases "
                    "(never used for training). It covers more target groups than HatEval (which annotates hate "
                    "towards <b>immigrants and women</b> only), so lower scores here mostly measure out-of-scope "
                    "generalisation. The non-hateful functionalities below measure <b>false positives</b>: neutral "
                    "or positive mentions of identity groups, counter-speech, negation and profanity.</div>",
                    unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([{"Model": config.MODEL_KEYS[m], "Accuracy": v["overall"]["accuracy"],
                                    "F1 (macro)": v["overall"]["f1_macro"],
                                    "Recall on hateful": v["overall"]["per_class"]["HATE_SPEECH"]["recall"]}
                                   for m, v in hcs.items()]).round(4), width="stretch", hide_index=True)
        fig = go.Figure()
        for m, v in hcs.items():
            st_ = v["non_hateful_stress_tests"]
            fig.add_bar(name=config.MODEL_KEYS[m], y=[s["description"] for s in st_],
                        x=[s["false_positive_rate"] for s in st_], orientation="h",
                        text=[f"{s['false_positive_rate']:.0%}" for s in st_], textposition="outside",
                        textfont=dict(color=config.TEXT_PRIMARY, size=11),
                        marker=dict(color=config.MODEL_COLORS[m], line=dict(color="white", width=2)),
                        hovertemplate=config.MODEL_KEYS[m] + " · %{y}: %{x:.1%} flagged as hate<extra></extra>")
        fig.update_xaxes(tickformat=".0%", range=[0, 1.1])
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style_fig(fig, 460, "False-positive rate on NON-hateful stress tests (lower is better)"),
                        width="stretch", config={"displayModeBar": False})
        m_sel = st.selectbox("Per-target breakdown for", list(hcs), format_func=lambda k: config.MODEL_KEYS[k],
                             key="ev_hc_model")
        tgt = pd.DataFrame(hcs[m_sel]["per_target_identity"])
        if not tgt.empty:
            st.dataframe(tgt.round(3), width="stretch", hide_index=True)
        with st.expander("Accuracy per HateCheck functionality"):
            st.dataframe(pd.DataFrame(hcs[m_sel]["per_functionality"]).round(3), width="stretch", hide_index=True)

# ---------------------------------------------------------------- training details
st.markdown("### Training details")
for m, v in mets.items():
    meta = v.get("meta", {})
    with st.expander(f"{config.MODEL_KEYS[m]} – training configuration"):
        if m == "lr" and meta.get("hyperparameter_search_on_dev"):
            st.markdown(f"Best on **dev** (macro-F1): `{meta['best_params']}`")
            st.dataframe(pd.DataFrame(meta["hyperparameter_search_on_dev"]), width="stretch", hide_index=True)
        if m == "beto" and meta:
            st.json({k: meta[k] for k in ("pretrained", "max_length", "epochs_completed", "learning_rate",
                                          "batch_size", "device", "train_minutes", "best_dev_f1_macro")
                     if k in meta})
            hist = pd.DataFrame(meta.get("log_history", []))
            if "eval_f1_macro" in hist:
                ev = hist.dropna(subset=["eval_f1_macro"])
                tr = hist.dropna(subset=["loss"]) if "loss" in hist else pd.DataFrame()
                c1, c2 = st.columns(2)
                f1 = go.Figure(go.Scatter(x=ev["epoch"], y=ev["eval_f1_macro"], mode="lines+markers",
                                          line=dict(color=config.MODEL_COLORS["beto"], width=2),
                                          marker=dict(size=9), hovertemplate="epoch %{x:.2f}: %{y:.4f}<extra></extra>"))
                c1.plotly_chart(style_fig(f1, 280, "Dev macro-F1 per epoch"), width="stretch",
                                config={"displayModeBar": False})
                if not tr.empty:
                    l = go.Figure(go.Scatter(x=tr["epoch"], y=tr["loss"], mode="lines",
                                             line=dict(color=config.MODEL_COLORS["lr"], width=2),
                                             hovertemplate="epoch %{x:.2f}: loss %{y:.4f}<extra></extra>"))
                    c2.plotly_chart(style_fig(l, 280, "Training loss"), width="stretch",
                                    config={"displayModeBar": False})
