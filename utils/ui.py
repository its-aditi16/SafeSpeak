"""Shared Streamlit UI helpers: styling, cards, charts, session-only history."""
from __future__ import annotations

import html
import time

import plotly.graph_objects as go
import streamlit as st

from models.model_utils import available_models
from utils import config

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1200px; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #0B1F3A 0%, #12325E 100%); }
section[data-testid="stSidebar"] * { color: #E8EEF7 !important; }
section[data-testid="stSidebar"] a[aria-current="page"] { background: rgba(255,255,255,0.14) !important; border-radius: 8px; }
.ss-hero { background: linear-gradient(120deg, #0B1F3A 0%, #1757ac 60%, #338ced 100%); color: #fff;
           border-radius: 20px; padding: 2.2rem 2.4rem; margin-bottom: 1.4rem; box-shadow: 0 10px 30px rgba(11,31,58,.18); }
.ss-hero h1 { color: #fff; font-size: 2.5rem; font-weight: 800; margin: 0; letter-spacing: -0.02em; }
.ss-hero p { color: #DCE8F8; font-size: 1.05rem; margin: .4rem 0 0 0; }
.ss-hero .ss-tag { display:inline-block; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.25);
                   padding: .2rem .7rem; border-radius: 999px; font-size: .78rem; margin-bottom: .8rem; }
.ss-page-title { font-size: 1.9rem; font-weight: 800; color: #0B1F3A; margin-bottom: .1rem; letter-spacing: -0.02em; }
.ss-page-sub { color: #5B6B82; margin-bottom: 1.2rem; }
.ss-card { background: #fff; border: 1px solid #E4EAF2; border-radius: 16px; padding: 1.1rem 1.3rem;
           box-shadow: 0 2px 10px rgba(11,31,58,.05); height: 100%; }
.ss-card h4 { margin: 0 0 .35rem 0; color: #0B1F3A; font-size: 1.02rem; }
.ss-card p { color: #5B6B82; margin: 0; font-size: .92rem; }
.ss-kpi { background: #fff; border: 1px solid #E4EAF2; border-radius: 16px; padding: 1rem 1.2rem;
          box-shadow: 0 2px 10px rgba(11,31,58,.05); }
.ss-kpi .lbl { color: #5B6B82; font-size: .82rem; font-weight: 600; text-transform: uppercase; letter-spacing: .04em; }
.ss-kpi .val { color: #0B1F3A; font-size: 1.9rem; font-weight: 800; line-height: 1.2; }
.ss-kpi .sub { color: #5B6B82; font-size: .8rem; }
.ss-result { border-radius: 18px; padding: 1.3rem 1.5rem; border: 1px solid #E4EAF2; background: #fff;
             box-shadow: 0 4px 18px rgba(11,31,58,.07); }
.ss-result .cat { font-size: 1.6rem; font-weight: 800; color: #0B1F3A; }
.ss-pill { display:inline-block; padding:.25rem .75rem; border-radius:999px; font-weight:700; font-size:.82rem; color:#0B1F3A; }
.ss-warn { background:#FFF7E6; border:1px solid #F5C56B; color:#6B4A00; border-radius:12px; padding:.7rem 1rem; font-weight:600; }
.ss-note { background:#F3F7FC; border:1px solid #DCE6F2; color:#33475F; border-radius:12px; padding:.7rem 1rem; font-size:.9rem; }
.ss-explain-text { font-size: 1.12rem; line-height: 2.1; background:#FAFBFD; border:1px solid #E4EAF2; border-radius:14px; padding: 1rem 1.2rem; }
div.stButton > button[kind="primary"] { background: linear-gradient(90deg, #1757ac, #257de0); border: 0; border-radius: 10px; font-weight: 700; }
div[data-testid="stMetric"] { background:#fff; border:1px solid #E4EAF2; border-radius:14px; padding:.7rem 1rem; }
</style>
"""


def setup_page() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    assets = config.ROOT_DIR / "assets"
    st.logo(str(assets / "logo.svg"), size="large", icon_image=str(assets / "icon.svg"))


def sidebar_status() -> None:
    with st.sidebar:
        st.markdown("---")
        st.markdown("**Model status**")
        for task in ("hate", "offensive", "sexism"):
            av = available_models(task)
            label = {"hate": "Hate speech", "offensive": "Offensive", "sexism": "Sexism"}[task]
            txt = ", ".join("LR" if m == "lr" else "BETO" for m in av) if av else "not trained"
            st.markdown(f"<span style='font-size:.85rem'>{'🟢' if av else '⚪'} {label}: {txt}</span>",
                        unsafe_allow_html=True)
        st.markdown("<div style='font-size:.75rem;opacity:.75;margin-top:1rem'>Assistive tool – predictions "
                    "are suggestions, not proof of intent. Nothing is stored after the session.</div>",
                    unsafe_allow_html=True)


def page_header(title: str, subtitle: str) -> None:
    st.markdown(f"<div class='ss-page-title'>{title}</div><div class='ss-page-sub'>{subtitle}</div>",
                unsafe_allow_html=True)


def kpi(label: str, value, sub: str = "") -> str:
    return (f"<div class='ss-kpi'><div class='lbl'>{html.escape(label)}</div>"
            f"<div class='val'>{value}</div><div class='sub'>{html.escape(sub)}</div></div>")


def card(title: str, body: str) -> str:
    return f"<div class='ss-card'><h4>{title}</h4><p>{body}</p></div>"


def category_pill(cat: str) -> str:
    c = config.CATEGORIES[cat]
    return (f"<span class='ss-pill' style='background:{c['bg']};border:1.5px solid {c['color']}'>"
            f"{c['icon']} {c['title']}</span>")


def model_selector(key: str, help_text: str | None = None) -> str | None:
    av = available_models("hate")
    if not av:
        st.error("No trained model found. Run `python -m preprocessing.prepare_dataset` and "
                 "`python -m models.train_ml` (see README).")
        return None
    default = av.index("beto") if "beto" in av else 0
    return st.radio("Classification model", av, index=default, horizontal=True, key=key,
                    format_func=lambda k: config.MODEL_KEYS[k], help=help_text)


# --------------------------------------------------------------------------
# Session-only analytics (never written to disk)
# --------------------------------------------------------------------------
def record_predictions(preds, source: str) -> None:
    hist = st.session_state.setdefault("history", [])
    now = time.strftime("%H:%M:%S")
    for p in preds:
        hist.append({"time": now, "source": source, "model": p.model, "category": p.category,
                     "confidence": p.confidence, "uncertain": p.uncertain})


# --------------------------------------------------------------------------
# Plotly
# --------------------------------------------------------------------------
def style_fig(fig: go.Figure, height: int = 360, title: str | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        title=dict(text=title, font=dict(size=15, color=config.TEXT_PRIMARY), x=0, xanchor="left") if title else None,
        font=dict(family="Inter, sans-serif", color=config.TEXT_SECONDARY, size=12),
        margin=dict(l=10, r=10, t=50 if title else 20, b=40),
        paper_bgcolor="white", plot_bgcolor="white",
        legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="left", x=0),
        uniformtext=dict(minsize=10, mode="hide"),
        barcornerradius=4, bargap=0.25, bargroupgap=0.06,
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    fig.update_xaxes(showgrid=False, linecolor="#D5DDE8")
    fig.update_yaxes(gridcolor="#EEF2F7", zeroline=False, linecolor="#D5DDE8")
    return fig


def probability_bars(probs: dict[str, float], title: str) -> go.Figure:
    names = list(probs)
    colors = [config.CATEGORIES.get(n, {}).get("color", "#9AA8BA") if n in config.CATEGORIES
              else "#9AA8BA" for n in names]
    labels = [config.CATEGORIES[n]["title"] if n in config.CATEGORIES else n.replace("_", " ").title()
              for n in names]
    fig = go.Figure(go.Bar(
        x=[probs[n] for n in names], y=labels, orientation="h",
        marker=dict(color=colors, line=dict(color="white", width=2)),
        text=[f"{probs[n]:.1%}" for n in names], textposition="outside",
        textfont=dict(color=config.TEXT_PRIMARY),
        hovertemplate="%{y}: %{x:.2%}<extra></extra>",
    ))
    fig.update_xaxes(range=[0, 1.12], tickformat=".0%")
    fig.add_vline(x=0.5, line_dash="dot", line_color="#9AA8BA", annotation_text="decision 0.5",
                  annotation_font_size=10)
    return style_fig(fig, height=200, title=title)


def contribution_chart(contribs: list[tuple[str, float]], explained_class: str) -> go.Figure:
    items = sorted(contribs, key=lambda x: x[1])
    words = [w for w, _ in items]
    vals = [v for _, v in items]
    colors = [config.DIVERGING["towards"] if v > 0 else config.DIVERGING["away"] for v in vals]
    fig = go.Figure(go.Bar(
        x=vals, y=words, orientation="h", marker=dict(color=colors, line=dict(color="white", width=2)),
        hovertemplate="«%{y}» weight %{x:+.4f}<extra></extra>",
    ))
    fig.add_vline(x=0, line_color="#9AA8BA")
    title_cls = config.CATEGORIES.get(explained_class, {}).get("title", explained_class)
    style_fig(fig, height=max(240, 32 * len(words) + 80),
              title=f"LIME word contributions (red → towards {title_cls}, blue → away)")
    fig.update_xaxes(title="contribution to predicted probability (local linear surrogate)")
    return fig


def confusion_heatmap(cm, labels, title: str) -> go.Figure:
    import numpy as np

    cm = np.array(cm)
    row_pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    text = [[f"{cm[i][j]}<br>({row_pct[i][j]:.0%} of true)" for j in range(len(labels))] for i in range(len(labels))]
    scale = [[i / (len(config.SEQUENTIAL_BLUE) - 1), c] for i, c in enumerate(config.SEQUENTIAL_BLUE)]
    fig = go.Figure(go.Heatmap(
        z=row_pct, x=labels, y=labels, text=text, texttemplate="%{text}", colorscale=scale,
        zmin=0, zmax=1, showscale=False, xgap=2, ygap=2,
        hovertemplate="true %{y} → predicted %{x}<br>%{text}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", title="True label")
    fig.update_xaxes(title="Predicted label", side="bottom")
    return style_fig(fig, height=340, title=title)
