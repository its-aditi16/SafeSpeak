import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from models.model_utils import available_models
from utils import config
from utils.helpers import load_json, load_task_data
from utils.ui import confusion_heatmap, kpi, page_header, style_fig

page_header("📊 Analytics Dashboard",
            "Session activity (kept in memory only) together with model performance and dataset statistics.")

# ---------------------------------------------------------------- session KPIs
hist = pd.DataFrame(st.session_state.get("history", []))
st.markdown("### This session")
counts = hist["category"].value_counts() if not hist.empty else pd.Series(dtype=int)
off_ready = bool(available_models("offensive"))
k = st.columns(5)
k[0].markdown(kpi("Texts analysed", f"{len(hist):,}", "single + batch"), unsafe_allow_html=True)
k[1].markdown(kpi("⛔ Hate speech", f"{counts.get('HATE_SPEECH', 0):,}"), unsafe_allow_html=True)
k[2].markdown(kpi("⚠️ Offensive", f"{counts.get('OFFENSIVE', 0):,}" if off_ready else "n/a",
                  "" if off_ready else "no offensive model trained"), unsafe_allow_html=True)
k[3].markdown(kpi("✅ Neutral", f"{counts.get('NEUTRAL', 0):,}" if off_ready else "n/a",
                  "" if off_ready else f"{counts.get('NON_HATE', 0):,} 'not hate' instead"), unsafe_allow_html=True)
k[4].markdown(kpi("Review recommended", f"{int(hist['uncertain'].sum()) if not hist.empty else 0:,}",
                  f"confidence < {config.UNCERTAINTY_THRESHOLD:.0%}"), unsafe_allow_html=True)

if hist.empty:
    st.markdown("<div class='ss-note' style='margin-top:.8rem'>No texts analysed in this session yet – use the "
                "Text Analyzer or Batch Analysis pages. Nothing is persisted after the browser session ends.</div>",
                unsafe_allow_html=True)
else:
    c1, c2 = st.columns(2)
    order = [c for c in config.CATEGORIES if c in counts.index]
    fig = go.Figure(go.Bar(
        x=[config.CATEGORIES[c]["title"] for c in order], y=[counts[c] for c in order],
        marker=dict(color=[config.CATEGORIES[c]["color"] for c in order], line=dict(color="white", width=2)),
        text=[f"{counts[c]:,}" for c in order], textposition="outside",
        hovertemplate="%{x}: %{y:,}<extra></extra>"))
    c1.plotly_chart(style_fig(fig, 320, "Classification distribution (session)"), width="stretch",
                    config={"displayModeBar": False})
    by_model = hist.groupby(["model", "category"]).size().reset_index(name="n")
    fig2 = go.Figure()
    for key, name in config.MODEL_KEYS.items():
        sub = by_model[by_model["model"] == name]
        if sub.empty:
            continue
        fig2.add_bar(name=name, x=[config.CATEGORIES[c]["title"] for c in sub["category"]], y=sub["n"],
                     marker=dict(color=config.MODEL_COLORS[key], line=dict(color="white", width=2)),
                     hovertemplate=name + " · %{x}: %{y:,}<extra></extra>")
    fig2.update_layout(showlegend=True)
    c2.plotly_chart(style_fig(fig2, 320, "Predictions per model (session)"), width="stretch",
                    config={"displayModeBar": False})
    reviews = st.session_state.get("reviews", {})
    if reviews:
        st.caption(f"Human review decisions recorded this session: {len(reviews)} – "
                   + ", ".join(f"{d}: {n}" for d, n in pd.Series([r['decision'] for r in reviews.values()]).value_counts().items()))

# ---------------------------------------------------------------- model performance
st.markdown("### Model performance (held-out HatEval-es test set)")
comp = load_json(config.REPORTS_DIR / "model_comparison.json")
mets = {m: load_json(config.metrics_path(m, "hate", "test")) for m in ("lr", "beto")}
mets = {m: v for m, v in mets.items() if v}
if not mets:
    st.info("No evaluation reports yet. Run `python -m evaluation.evaluate`.")
else:
    names = {"accuracy": "Accuracy", "precision_macro": "Precision (macro)", "recall_macro": "Recall (macro)",
             "f1_macro": "F1 (macro)", "f1_weighted": "F1 (weighted)"}
    fig3 = go.Figure()
    for m, v in mets.items():
        fig3.add_bar(name=config.MODEL_KEYS[m], x=list(names.values()), y=[v[k] for k in names],
                     marker=dict(color=config.MODEL_COLORS[m], line=dict(color="white", width=2)),
                     text=[f"{v[k]:.3f}" for k in names], textposition="outside",
                     textfont=dict(color=config.TEXT_PRIMARY, size=11),
                     hovertemplate=config.MODEL_KEYS[m] + " · %{x}: %{y:.4f}<extra></extra>")
    fig3.update_yaxes(range=[0, 1.08])
    c1, c2 = st.columns([3, 2])
    c1.plotly_chart(style_fig(fig3, 360, "Model comparison"), width="stretch", config={"displayModeBar": False})
    sel = c2.selectbox("Confusion matrix for", list(mets), format_func=lambda k: config.MODEL_KEYS[k], key="an_cm")
    c2.plotly_chart(confusion_heatmap(mets[sel]["confusion_matrix"], mets[sel]["labels"],
                                      f"Confusion matrix – {config.MODEL_KEYS[sel]}"),
                    width="stretch", config={"displayModeBar": False})
    if comp:
        st.dataframe(pd.DataFrame(comp).drop(columns=["model_key"], errors="ignore").round(4),
                     width="stretch", hide_index=True)

# ---------------------------------------------------------------- dataset
st.markdown("### Dataset distribution & class imbalance")
try:
    data = load_task_data("hate")
except FileNotFoundError:
    st.info("Processed dataset not found. Run `python -m preprocessing.prepare_dataset`.")
    st.stop()
tab = data.groupby(["split", "label"]).size().unstack(fill_value=0).reindex(["train", "dev", "test"])
c1, c2 = st.columns(2)
fig4 = go.Figure()
for lab in ["NON_HATE", "HATE_SPEECH"]:
    fig4.add_bar(name=config.CATEGORIES[lab]["title"], x=tab.index, y=tab[lab],
                 marker=dict(color=config.CATEGORIES[lab]["color"], line=dict(color="white", width=2)),
                 text=tab[lab], textposition="inside", hovertemplate="%{x} · " + lab + ": %{y:,}<extra></extra>")
fig4.update_layout(barmode="stack")
c1.plotly_chart(style_fig(fig4, 340, "HatEval-es examples per split (after cleaning)"), width="stretch",
                config={"displayModeBar": False})
share = tab.div(tab.sum(axis=1), axis=0)
fig5 = go.Figure()
for lab in ["NON_HATE", "HATE_SPEECH"]:
    fig5.add_bar(name=config.CATEGORIES[lab]["title"], y=share.index, x=share[lab], orientation="h",
                 marker=dict(color=config.CATEGORIES[lab]["color"], line=dict(color="white", width=2)),
                 text=[f"{v:.1%}" for v in share[lab]], textposition="inside",
                 hovertemplate="%{y} · " + lab + ": %{x:.1%}<extra></extra>")
fig5.update_layout(barmode="stack")
fig5.update_xaxes(tickformat=".0%", range=[0, 1])
c2.plotly_chart(style_fig(fig5, 340, "Class balance per split"), width="stretch", config={"displayModeBar": False})
log = load_json(config.METADATA_DIR / "hate_leakage_and_split_log.json") or {}
if log:
    st.caption(f"Train imbalance ratio (majority/minority): {log.get('train_imbalance_ratio_majority_to_minority')} · "
               f"removed: {log.get('conflicting_label_rows_removed', 0)} conflicting-label rows, "
               f"{log.get('within_split_duplicates_removed', 0)} within-split duplicates, "
               f"{log.get('cross_split_exact_overlaps_removed', 0)} cross-split exact and "
               f"{log.get('cross_split_near_duplicates_removed', 0)} near-duplicate overlaps.")
st.dataframe(tab.assign(total=tab.sum(axis=1)), width="stretch")
