import io

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from models.predict import SafeSpeakPredictor
from utils import config
from utils.ui import model_selector, page_header, record_predictions, style_fig

page_header("📄 Batch Analysis",
            "Upload a CSV of Spanish comments. Messages are never deleted or censored – they are labelled for review. "
            "The file is processed in memory and not stored.")

MAX_ROWS = 20000


@st.cache_resource(show_spinner="Loading model…")
def get_predictor(model_key: str) -> SafeSpeakPredictor:
    return SafeSpeakPredictor(model_key)


def read_csv(data: bytes) -> pd.DataFrame:
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(data), encoding=enc, sep=None, engine="python")
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue
    raise ValueError("Could not parse the file as CSV.")


up = st.file_uploader("CSV file", type=["csv", "tsv", "txt"], key="ba_file")
if up is None:
    st.markdown("<div class='ss-note'>Expected: a CSV file with one comment per row and at least one text column. "
                "Delimiter and encoding (UTF-8 / Latin-1) are detected automatically.</div>",
                unsafe_allow_html=True)
    st.stop()

try:
    df = read_csv(up.getvalue())
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not read the file: {exc}")
    st.stop()

st.success(f"Loaded **{len(df):,} rows** × {df.shape[1]} columns from `{up.name}`.")
text_cols = [c for c in df.columns if df[c].dtype == object or str(df[c].dtype).startswith("str")] or list(df.columns)
guess = next((c for c in text_cols if str(c).lower() in {"text", "texto", "comment", "comentario", "tweet", "mensaje"}),
             text_cols[0])
c1, c2 = st.columns([2, 3])
with c1:
    col = st.selectbox("Text column", list(df.columns), index=list(df.columns).index(guess), key="ba_col")
    model_key = model_selector("ba_model")
with c2:
    st.dataframe(df[[col]].head(5), width="stretch", hide_index=True)

n = min(len(df), MAX_ROWS)
if len(df) > MAX_ROWS:
    st.warning(f"Only the first {MAX_ROWS:,} rows will be analysed.")

if st.button(f"Analyze {n:,} rows", type="primary", disabled=model_key is None):
    texts = df[col].head(n).fillna("").astype(str).tolist()
    bar = st.progress(0.0, text="Analysing…")
    preds = get_predictor(model_key).predict(
        texts, batch_size=32 if model_key == "beto" else 512,
        progress=lambda f: bar.progress(f, text=f"Analysing… {f:.0%}"))
    bar.empty()
    record_predictions(preds, "Batch Analysis")
    out = pd.DataFrame({
        "Original Text": [p.text for p in preds],
        "Predicted Category": [config.CATEGORIES[p.category]["title"] for p in preds],
        "Confidence": [round(p.confidence, 4) for p in preds],
        "Language": [p.language for p in preds],
        "Model Used": [p.model for p in preds],
        "Hate Probability": [round(p.task_probabilities["hate"]["HATE_SPEECH"], 4) for p in preds],
        "Human Review Recommended": [p.uncertain or p.language != "es" for p in preds],
        "Reviewer Label": ["" for _ in preds],
    })
    st.session_state["ba_result"] = out

out = st.session_state.get("ba_result")
if out is not None:
    st.markdown("### Results")
    k1, k2, k3, k4 = st.columns(4)
    vc = out["Predicted Category"].value_counts()
    k1.metric("Rows analysed", f"{len(out):,}")
    k2.metric("Hate speech", f"{vc.get('Hate Speech', 0):,}")
    k3.metric("Review recommended", f"{int(out['Human Review Recommended'].sum()):,}")
    k4.metric("Possibly non-Spanish", f"{int((out['Language'] != 'es').sum()):,}")

    order = [c["title"] for c in config.CATEGORIES.values() if c["title"] in vc.index]
    colors = {c["title"]: c["color"] for c in config.CATEGORIES.values()}
    fig = go.Figure(go.Bar(x=order, y=[vc[o] for o in order], marker_color=[colors[o] for o in order],
                           text=[f"{vc[o]:,}" for o in order], textposition="outside",
                           hovertemplate="%{x}: %{y:,}<extra></extra>"))
    st.plotly_chart(style_fig(fig, 300, "Predicted category distribution"), width="stretch",
                    config={"displayModeBar": False})

    flt = st.multiselect("Filter categories", order, default=order, key="ba_filter")
    only_review = st.checkbox("Only rows where human review is recommended", key="ba_only_review")
    view = out[out["Predicted Category"].isin(flt)]
    if only_review:
        view = view[view["Human Review Recommended"]]
    st.caption("You can type a reviewer decision in the **Reviewer Label** column; it is included in the export.")
    edited = st.data_editor(
        view, width="stretch", hide_index=True, key="ba_editor",
        disabled=[c for c in out.columns if c != "Reviewer Label"],
        column_config={
            "Confidence": st.column_config.ProgressColumn("Confidence", min_value=0.0, max_value=1.0, format="%.2f"),
            "Original Text": st.column_config.TextColumn(width="large"),
            "Reviewer Label": st.column_config.SelectboxColumn(
                options=["", "Agree", "Not harmful", "Hate speech", "Offensive", "Unsure"]),
        },
    )
    export = out.copy()
    export.loc[edited.index, "Reviewer Label"] = edited["Reviewer Label"]
    st.download_button("⬇️ Download results (CSV)", export.to_csv(index=False).encode("utf-8-sig"),
                       file_name="safespeak_results.csv", mime="text/csv", type="primary")
