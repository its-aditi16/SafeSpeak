"""SafeSpeak – Streamlit entry point.

    streamlit run app.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import streamlit as st  # noqa: E402

st.set_page_config(page_title="SafeSpeak", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")

from utils.ui import setup_page, sidebar_status  # noqa: E402

PAGES = [
    st.Page("pages/0_Home.py", title="Home", icon="🏠", default=True),
    st.Page("pages/1_Text_Analyzer.py", title="Text Analyzer", icon="🔎"),
    st.Page("pages/2_Batch_Analysis.py", title="Batch Analysis", icon="📄"),
    st.Page("pages/3_Explainable_AI.py", title="Explainable AI", icon="🧠"),
    st.Page("pages/4_Analytics.py", title="Analytics Dashboard", icon="📊"),
    st.Page("pages/5_Model_Evaluation.py", title="Model Evaluation", icon="🧪"),
    st.Page("pages/6_About.py", title="About SafeSpeak", icon="ℹ️"),
]

nav = st.navigation(PAGES)
setup_page()
sidebar_status()
nav.run()
