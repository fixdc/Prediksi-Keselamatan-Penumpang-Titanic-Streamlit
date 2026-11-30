import base64
import os
import re
from html import escape

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ==============================================================================
# KONFIGURASI HALAMAN & KONSTANTA
# ==============================================================================
st.set_page_config(
    page_title="Prediksi Keselamatan Titanic",
    page_icon="🚢",
    layout="wide",
)
# ------------------------------------------------------------------------------
# TEMA: gelap (default) & terang. Pilihan diatur lewat toggle di sidebar.
# ------------------------------------------------------------------------------
THEMES = {
    "dark": dict(
        bg="#08121C", panel="#0E1B29", panel_2="#13253A", line="#1F3349", side="#0A1520",
        ink="#EDE8DB", body="#C3CFDB", muted="#8EA2B6", faint="#5F7388",
        brass="#D4A95F", brass_soft="rgba(212, 169, 95, 0.14)",
        brass_line="rgba(212, 169, 95, 0.40)", brass_hover="#E2BC78", on_brass="#1B1405",
        teal="#3FB6A8", coral="#E8694F", blue="#6FA8DC", violet="#A99BD6",
        ok_bg="rgba(63, 182, 168, 0.10)", ok_line="rgba(63, 182, 168, 0.45)",
        bad_bg="rgba(232, 105, 79, 0.10)", bad_line="rgba(232, 105, 79, 0.45)",
        grid="rgba(143, 163, 184, 0.12)",
        teal_a="rgba(63, 182, 168, 0.45)", brass_a="rgba(212, 169, 95, 0.35)",
        coral_a="rgba(232, 105, 79, 0.45)", hi="rgba(63, 182, 168, 0.35)",
        plotly_template="plotly_dark",
    ),
    "light": dict(
        bg="#F5F2EA", panel="#FFFFFF", panel_2="#EEE9DD", line="#DDD6C6", side="#EFEADF",
        ink="#15212F", body="#3A4858", muted="#5A6979", faint="#6F7D8C",
        brass="#9A6B14", brass_soft="rgba(154, 107, 20, 0.12)",
        brass_line="rgba(154, 107, 20, 0.40)", brass_hover="#7F5810", on_brass="#FFFFFF",
        teal="#1F8A7E", coral="#C8472D", blue="#2F6DA8", violet="#6B5BB0",
        ok_bg="rgba(31, 138, 126, 0.10)", ok_line="rgba(31, 138, 126, 0.45)",
        bad_bg="rgba(200, 71, 45, 0.08)", bad_line="rgba(200, 71, 45, 0.45)",
        grid="rgba(60, 80, 100, 0.12)",
        teal_a="rgba(31, 138, 126, 0.35)", brass_a="rgba(154, 107, 20, 0.28)",
        coral_a="rgba(200, 71, 45, 0.35)", hi="rgba(31, 138, 126, 0.25)",
        plotly_template="plotly_white",
    ),
}

LIGHT = st.session_state.get("light_mode", False)
T = THEMES["light" if LIGHT else "dark"]
pio.templates.default = T["plotly_template"]

DATA_PATH = "train.csv"
LOCAL_IMG = "assets/titanic.jpg"  # Opsional: taruh foto lokal di sini
IMG_URL = "https://upload.wikimedia.org/wikipedia/commons/f/fd/RMS_Titanic_3.jpg"

LABEL = {0: "Tidak Selamat", 1: "Selamat"}
COLOR = {"Tidak Selamat": T["coral"], "Selamat": T["teal"]}

# Fare & Embarked tidak dipakai sebagai fitur model (juga tidak ada di form simulasi)
NUM = ["Age", "SibSp", "Parch", "FamilySize", "IsAlone"]
CAT = ["Pclass", "Sex", "Title"]

# ==============================================================================
# CUSTOM CSS & STYLING
# ==============================================================================
CSS_VARS = "".join(
    f"--{k.replace('_', '-')}: {v};" for k, v in T.items() if k != "plotly_template"
)

BASE_CSS = r"""
/* ---------- Tipografi ---------- */
html, body, .stApp, .stApp p, .stApp label, .stApp li,
.stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp button, .stApp input, .stApp textarea, .stApp table,
[data-testid="stMarkdownContainer"],
[data-testid="stMetricValue"],
[data-testid="stMetricLabel"],
[data-testid="stSidebar"] p,
[data-baseweb="tab"],
[data-baseweb="select"] {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}

.stApp h1, .stApp h2, .stApp h3 {
    font-family: var(--serif) !important;
    font-weight: 600 !important;
    letter-spacing: -0.01em;
    color: var(--ink);
}

.stApp { background: var(--bg); color: var(--body); }
[data-testid="stAppViewContainer"], [data-testid="stMain"] { background: var(--bg); }
[data-testid="stMarkdownContainer"] { color: var(--body); }
[data-testid="stMarkdownContainer"] strong { color: var(--ink); }
.stApp p, .stApp li, .stApp label { font-size: 0.92rem; line-height: 1.65; }
.stApp h1 { font-size: 1.9rem !important; }
.stApp h2 { font-size: 1.4rem !important; }
.stApp h3 { font-size: 1.2rem !important; }
.stApp hr { border-color: var(--line); }

/* ---------- Layout ---------- */
[data-testid="stHeader"] { background: transparent; }
[data-testid="stHeader"] button,
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stExpandSidebarButton"] { color: var(--muted); }
[data-testid="stDecoration"], .stAppDeployButton, footer, #MainMenu { display: none !important; }

.block-container {
    padding-top: 2.4rem;
    padding-bottom: 4rem;
    max-width: 1180px;
}

[data-testid="stVerticalBlock"] { gap: 1rem; }

/* ---------- Header halaman & judul bagian ---------- */
.page-head {
    margin: 0 0 1.6rem 0;
    padding-bottom: 1.1rem;
    border-bottom: 1px solid var(--line);
}
.stApp .page-head h1 { margin: 0 0 0.4rem 0; font-size: 2rem !important; line-height: 1.2; }
.stApp .page-head p { margin: 0; color: var(--muted); max-width: 72ch; }

.sect { margin: 2.2rem 0 0.2rem 0; }
.stApp .sect h3 { margin: 0; font-size: 1.25rem !important; }
.stApp .sect p { margin: 0.25rem 0 0 0; color: var(--muted); font-size: 0.86rem; }

/* ---------- Hero (overlay tetap gelap agar teks putih terbaca di dua tema) ---------- */
.hero {
    position: relative;
    min-height: 290px;
    display: flex;
    align-items: flex-end;
    margin-bottom: 1.6rem;
    border: 1px solid var(--line);
    border-radius: 20px;
    overflow: hidden;
    background-color: var(--panel);
    background-size: cover;
    background-position: center 45%;
}
.hero::before {
    content: "";
    position: absolute;
    inset: 0;
    background: linear-gradient(180deg, rgba(8, 18, 28, 0.25) 0%, rgba(8, 18, 28, 0.94) 100%);
}
.hero-body { position: relative; padding: 2rem 2.3rem; max-width: 760px; }
.stApp .hero h1 {
    margin: 0 0 0.6rem 0;
    font-size: 2.3rem !important;
    line-height: 1.15;
    color: #FFFFFF;
}
.stApp .hero p { margin: 0; font-size: 1rem; color: #C9D4DF; }

/* ---------- Kartu ---------- */
.card {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 1.15rem 1.3rem;
    height: 100%;
    font-size: 0.88rem;
    line-height: 1.7;
    color: var(--body);
}
.card h4 {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    margin: 0 0 0.6rem 0;
    font-size: 1rem;
    font-weight: 700;
    color: var(--ink);
}
.card .chip {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex: none;
    width: 2rem;
    height: 2rem;
    border-radius: 8px;
    background: var(--brass-soft);
    color: var(--brass);
    font-size: 1rem;
    font-weight: 700;
}
.card b, .card strong { color: var(--ink); }
.card code { color: var(--brass); background: var(--brass-soft); padding: 0.05rem 0.35rem; border-radius: 5px; }
.card ul { margin: 0; padding-left: 1.1rem; }
.card li { margin-bottom: 0.4rem; font-size: 0.88rem; }

/* label fitur berbentuk chip */
.tags { display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 0.55rem 0 0.75rem 0; }
.tags span {
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    background: var(--brass-soft);
    border: 1px solid var(--brass-line);
    color: var(--ink);
    font-size: 0.78rem;
    font-weight: 600;
}

/* kartu dalam kolom dibuat sama tinggi */
[data-testid="stColumn"] > [data-testid="stVerticalBlock"],
[data-testid="column"] > div > [data-testid="stVerticalBlock"] { height: 100%; }
[data-testid="stElementContainer"]:has(> [data-testid="stMarkdownContainer"] > .card),
[data-testid="stMarkdownContainer"]:has(> .card) { height: 100%; }

/* ---------- Catatan dengan warna teks adaptif ---------- */
.note-box {
    background: var(--panel) !important;
    color: var(--ink) !important;
    border: 1px solid var(--line);
    border-left: 3px solid var(--brass);
    border-radius: 12px;
    padding: 0.85rem 1rem;
    font-size: 0.9rem;
    line-height: 1.65;
}
.note-box, .note-box * {
    color: var(--ink) !important;
}

/* ---------- Kotak hasil prediksi ---------- */
.result {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 1rem 2rem;
    padding: 1.3rem 1.6rem;
    border: 1px solid;
    border-radius: 16px;
}
.result.ok { background: var(--ok-bg); border-color: var(--ok-line); }
.result.bad { background: var(--bad-bg); border-color: var(--bad-line); }
.stApp .result p.verdict {
    margin: 0;
    font-family: var(--serif);
    font-size: 1.4rem;
    font-weight: 600;
    color: var(--ink);
}
.stApp .result p.sub { margin: 0.25rem 0 0 0; font-size: 0.88rem; color: var(--muted); }
.result .pct { font-family: var(--serif); font-size: 2.8rem; font-weight: 700; line-height: 1; }
.result.ok .pct { color: var(--teal); }
.result.bad .pct { color: var(--coral); }

/* ---------- Daftar langkah ---------- */
.steps { list-style: none; counter-reset: step; margin: 0; padding: 0; }
.steps li {
    counter-increment: step;
    position: relative;
    margin: 0;
    padding: 0.25rem 0 1.15rem 3rem;
    font-size: 0.9rem;
    line-height: 1.65;
    color: var(--body);
}
.steps li::before {
    content: counter(step);
    position: absolute;
    left: 0;
    top: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    width: 2rem;
    height: 2rem;
    border-radius: 50%;
    background: var(--panel-2);
    border: 1px solid var(--line);
    color: var(--brass);
    font-size: 0.85rem;
    font-weight: 700;
}
.steps li:not(:last-child)::after {
    content: "";
    position: absolute;
    left: 1rem;
    top: 2.25rem;
    bottom: 0.2rem;
    width: 1px;
    background: var(--line);
}
.steps b { color: var(--ink); }
.steps code { color: var(--brass); background: var(--brass-soft); padding: 0.05rem 0.35rem; border-radius: 5px; }


/* Catatan preprocessing: warna dikunci mengikuti variabel tema */
.preprocess-note {
    display: block;
    width: 100%;
    box-sizing: border-box;
    padding: 0.9rem 1rem;
    margin: 0.25rem 0 0.5rem 0;
    color: var(--ink) !important;
    background: var(--panel) !important;
    border: 1px solid var(--line);
    border-left: 3px solid var(--brass);
    border-radius: 10px;
    font-size: 0.9rem;
    line-height: 1.65;
}
.preprocess-note,
.preprocess-note * {
    color: var(--ink) !important;
    -webkit-text-fill-color: var(--ink) !important;
}
.preprocess-note code {
    background: var(--brass-soft) !important;
    border-radius: 4px;
    padding: 0.05rem 0.3rem;
    font-size: 0.88em;
}

/* ---------- Tabel (pengganti st.dataframe agar ikut tema) ---------- */
.tbl-wrap {
    overflow-x: auto;
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 12px;
}
.tbl { width: 100%; border-collapse: collapse; font-size: 0.84rem; color: var(--body); }
.tbl th, .tbl td {
    padding: 0.55rem 0.85rem;
    text-align: left !important;
    vertical-align: top;
    border: none;
    border-bottom: 1px solid var(--line);
}
.tbl thead th { background: var(--panel-2); color: var(--muted); font-weight: 600; white-space: nowrap; }
.tbl tbody th { color: var(--ink); font-weight: 600; background: transparent; white-space: nowrap; }
.tbl tbody tr:last-child td, .tbl tbody tr:last-child th { border-bottom: none; }
.tbl tbody tr:hover td { background: var(--brass-soft); }
.tbl-nowrap .tbl td { white-space: nowrap; }

/* ---------- Metric ---------- */
[data-testid="stMetric"] {
    background: var(--panel);
    border: 1px solid var(--line);
    padding: 0.95rem 1.15rem;
    border-radius: 14px;
}
[data-testid="stMetricLabel"] p { font-size: 0.78rem; color: var(--muted); }
[data-testid="stMetricValue"] { color: var(--ink); font-weight: 700; }
[data-testid="stMetricValue"] > div { font-size: 1.5rem; white-space: normal; line-height: 1.25; }

/* ---------- Tab, expander, form, alert ---------- */
[data-baseweb="tab-list"] { gap: 0.3rem; border-bottom: 1px solid var(--line); }
[data-baseweb="tab"] { padding: 0.65rem 1rem; background: transparent; color: var(--muted); font-weight: 600; font-size: 0.9rem; }
[data-baseweb="tab"] p { color: inherit !important; }
[data-baseweb="tab"][aria-selected="true"] { color: var(--ink); }
[data-baseweb="tab-highlight"] { background: var(--brass) !important; height: 2px; }
[data-baseweb="tab-border"] { background: transparent !important; }
[data-baseweb="tab-panel"] { padding-top: 1.3rem; }

[data-testid="stExpander"] { background: var(--panel); border: 1px solid var(--line); border-radius: 14px; }
[data-testid="stExpander"] details { border: none; background: transparent; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: var(--ink) !important; }

[data-testid="stForm"] { background: var(--panel); border: 1px solid var(--line); border-radius: 16px; padding: 1.5rem; }

[data-testid="stAlert"] {
    background: var(--panel) !important;
    border: 1px solid var(--line);
    border-left: 3px solid var(--brass);
    border-radius: 12px;
}
[data-testid="stAlert"] *,
[data-testid="stAlert"] p,
[data-testid="stAlert"] code,
[data-testid="stAlert"] span {
    color: var(--ink) !important;
}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color: var(--muted); }

/* Pesan fitur akhir: warna teks mengikuti tema agar terbaca di Dark Mode */
.feature-note {
    background: var(--panel) !important;
    color: var(--ink) !important;
    border: 1px solid var(--ok-line);
    border-left: 3px solid var(--teal);
    border-radius: 12px;
    padding: 0.85rem 1rem;
    font-size: 0.9rem;
    line-height: 1.6;
    font-weight: 600;
}
.feature-note * { color: var(--ink) !important; }

[data-baseweb="tag"] { background: var(--brass-soft) !important; border: 1px solid var(--brass-line); color: var(--ink) !important; }
[data-baseweb="slider"] [role="slider"] { background: var(--brass) !important; }
[data-testid="stSliderThumbValue"] { color: var(--brass) !important; }
[data-testid="stTickBarMin"], [data-testid="stTickBarMax"] { color: var(--muted) !important; }

/* ---------- Input & widget ---------- */
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p,
[data-testid="stCheckbox"] label, [data-testid="stCheckbox"] label p,
[data-testid="stToggle"] label, [data-testid="stToggle"] label p,
[data-testid="stRadio"] label, [data-testid="stRadio"] label p { color: var(--body) !important; }

[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="textarea"],
[data-baseweb="select"] > div {
    background: var(--panel) !important;
    border-color: var(--line) !important;
}
[data-baseweb="input"] input, [data-baseweb="base-input"] input, textarea {
    color: var(--ink) !important;
    -webkit-text-fill-color: var(--ink) !important;
}
[data-baseweb="select"] div, [data-baseweb="select"] span { color: var(--ink) !important; }
[data-baseweb="select"] svg { fill: var(--muted) !important; }
[data-testid="stNumberInputStepUp"], [data-testid="stNumberInputStepDown"] {
    background: var(--panel-2) !important;
    color: var(--ink) !important;
}

[data-baseweb="popover"] > div, [data-baseweb="popover"] ul, [data-baseweb="popover"] [data-baseweb="menu"] {
    background: var(--panel) !important;
    color: var(--ink) !important;
}
[data-baseweb="popover"] li { background: var(--panel) !important; color: var(--ink) !important; }
[data-baseweb="popover"] li:hover, [data-baseweb="popover"] li[aria-selected="true"] { background: var(--panel-2) !important; }

[data-testid="stFormSubmitButton"] > button {
    background: var(--brass);
    color: var(--on-brass);
    border: none;
    border-radius: 10px;
    padding: 0.55rem 1.5rem;
    font-weight: 700;
}
[data-testid="stFormSubmitButton"] > button:hover { background: var(--brass-hover); color: var(--on-brass); }
[data-testid="stFormSubmitButton"] > button p { color: inherit !important; font-weight: 700; }

button:focus-visible { outline: 2px solid var(--brass) !important; outline-offset: 2px; }

/* modebar Plotly hanya muncul saat hover */
.js-plotly-plot .modebar { opacity: 0; transition: opacity 0.15s; }
.js-plotly-plot:hover .modebar { opacity: 1; }


/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background: var(--side);
    border-right: 1px solid var(--line);
}

/* Beri ruang yang konsisten pada seluruh isi sidebar */
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding: 1.25rem 0.9rem 1rem 0.9rem !important;
    box-sizing: border-box !important;
    overflow-y: auto !important;
}

/* Jarak antar elemen sidebar dibuat stabil */
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.55rem !important;
}

/* Pastikan setiap blok markdown punya tinggi sesuai kontennya */
[data-testid="stSidebar"] [data-testid="stElementContainer"] {
    min-width: 0;
}

/* Judul kelompok menu tidak menempel/tertindih tombol */
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.nav-title) {
    margin-top: 0.25rem !important;
    margin-bottom: 0.25rem !important;
}

.nav-title {
    display: block;
    box-sizing: border-box;
    min-height: 1.9rem;
    line-height: 1.4 !important;
    margin: 0 !important;
    padding: 0.45rem 0.5rem 0.35rem 0.5rem !important;
    font-size: 0.73rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--faint);
}

[data-testid="stSidebar"] .stButton {
    width: 100% !important;
    margin: 0 !important;
}

[data-testid="stSidebar"] .stButton > button {
    width: 100% !important;
    min-height: 2.65rem !important;
    padding: 0.55rem 0.8rem !important;
    margin: 0 !important;

    display: flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    gap: 0.65rem !important;

    background: transparent !important;
    border: 1px solid transparent !important;
    border-left: 3px solid transparent !important;
    border-radius: 8px !important;

    color: var(--muted) !important;
    box-shadow: none !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;

    transition: all 0.2s ease;
}

/* Teks menu */
[data-testid="stSidebar"] .stButton > button p {
    color: inherit !important;
    font-size: 0.88rem !important;
    margin: 0 !important;
}

/* Ikon menu */
[data-testid="stSidebar"] .stButton > button svg {
    width: 18px !important;
    height: 18px !important;
    flex-shrink: 0 !important;
}

/* Hover */
[data-testid="stSidebar"] .stButton > button:hover {
    background: var(--panel) !important;
    color: var(--ink) !important;
    border-color: var(--line) !important;
}

/* Menu aktif */
[data-testid="stSidebar"] .stButton > button[kind="primary"],
[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] {
    background: var(--panel-2) !important;
    color: var(--ink) !important;
    border: 1px solid var(--line) !important;
    border-left: 3px solid var(--brass) !important;
    border-radius: 0 8px 8px 0 !important;
    font-weight: 700 !important;
}

/* Identitas aplikasi */
.nav-brand {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.45rem 0.4rem 1.1rem 0.4rem;
    margin-bottom: 0.4rem;
    border-bottom: 1px solid var(--line);
}

.nav-mark {
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    width: 2.6rem;
    height: 2.6rem;
    border-radius: 10px;
    background: var(--brass-soft);
    border: 1px solid var(--brass-line);
    font-size: 1.2rem;
}

.nav-brand b {
    display: block;
    font-family: var(--serif);
    font-size: 1.08rem;
    line-height: 1.3;
    color: var(--ink);
}

.nav-brand small {
    display: block;
    color: var(--muted);
    font-size: 0.76rem;
    margin-top: 0.15rem;
}

/* Judul kelompok menu diatur pada blok layout sidebar di atas. */

/* Footer sidebar */
.nav-foot {
    padding: 0.4rem 0.5rem;
    font-size: 0.74rem;
    line-height: 1.6;
    color: var(--faint);
}

/* Garis pemisah */
[data-testid="stSidebar"] hr {
    border-color: var(--line) !important;
    margin: 0.7rem 0 !important;
}

/* Scrollbar sidebar */
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    scrollbar-width: thin;
    scrollbar-color: var(--line) transparent;
}

[data-testid="stSidebar"] [data-testid="stSidebarContent"]::-webkit-scrollbar {
    width: 5px;
}

[data-testid="stSidebar"] [data-testid="stSidebarContent"]::-webkit-scrollbar-thumb {
    background: var(--line);
    border-radius: 10px;
}

/* ---------- Layar kecil ---------- */
@media (max-width: 640px) {
    .hero { min-height: 230px; }
    .hero-body { padding: 1.3rem; }
    .stApp .hero h1 { font-size: 1.65rem !important; }
    .result .pct { font-size: 2.2rem; }
}
"""

st.markdown(
    "<style>\n"
    "@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700"
    "&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');\n"
    ":root {"
    + CSS_VARS
    + "--serif: 'Fraunces', Georgia, serif; color-scheme: "
    + ("light" if LIGHT else "dark")
    + ";}\n"
    + BASE_CSS
    + "</style>",
    unsafe_allow_html=True,
)


def style_chart(fig, height=380):
    fig.update_layout(
        font=dict(family="Plus Jakarta Sans, sans-serif", size=12, color=T["muted"]),
        title=dict(font=dict(size=15, color=T["ink"]), x=0, xanchor="left"),
        colorway=[T["brass"], T["blue"], T["teal"], T["coral"], T["violet"]],
        height=int(height * 0.85),
        margin=dict(l=8, r=8, t=56, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            title_text="",
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(
                family="Plus Jakarta Sans, sans-serif",
                size=12,
                color=T["ink"],
            ),
        ),
        hoverlabel=dict(
            bgcolor=T["panel_2"],
            bordercolor=T["line"],
            font=dict(family="Plus Jakarta Sans, sans-serif", color=T["ink"]),
        ),
    )
    fig.update_xaxes(gridcolor=T["grid"], linecolor=T["line"], zeroline=False)
    fig.update_yaxes(gridcolor=T["grid"], linecolor=T["line"], zeroline=False)
    fig.update_traces(textposition="outside", cliponaxis=False, selector=dict(type="bar"))
    return fig


def image_src():
    src = IMG_URL
    if os.path.exists(LOCAL_IMG):
        with open(LOCAL_IMG, "rb") as f:
            encoded = base64.b64encode(f.read()).decode()
            src = f"data:image/jpeg;base64,{encoded}"
    return src


def page_header(title, subtitle=""):
    sub = f"<p>{subtitle}</p>" if subtitle else ""
    st.markdown(
        f'<div class="page-head"><h1>{title}</h1>{sub}</div>', unsafe_allow_html=True
    )


def section(title, desc=""):
    d = f"<p>{desc}</p>" if desc else ""
    st.markdown(f'<div class="sect"><h3>{title}</h3>{d}</div>', unsafe_allow_html=True)


def card(icon, title, body):
    return (
        f'<div class="card"><h4><span class="chip">{icon}</span>{title}</h4>{body}</div>'
    )


def show_table(data, index=False, styled=None, nowrap=False):
    """Tabel HTML bergaya aplikasi (st.dataframe tidak bisa mengikuti tema kustom)."""
    if styled is not None:
        html = styled.set_table_attributes('class="tbl"').to_html()
    else:
        html = data.to_html(index=index, border=0, na_rep="–", classes="tbl")
    cls = "tbl-wrap tbl-nowrap" if nowrap else "tbl-wrap"
    st.markdown(
        f'<div class="{cls}">{html.replace(chr(10), "")}</div>', unsafe_allow_html=True
    )


# ==============================================================================
# FUNGSI PREPROCESSING & MACHINE LEARNING
# ==============================================================================
def extract_title(name):
    match = re.search(r",\s*([^\.]+)\.", str(name))
    title = match.group(1).strip() if match else "Mr"
    title = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}.get(title, title)
    return title if title in ("Mr", "Mrs", "Miss", "Master") else "Rare"


@st.cache_data
def engineer(df):
    d = df.copy()
    d["Title"] = d["Name"].apply(extract_title)
    d["FamilySize"] = d["SibSp"] + d["Parch"] + 1
    d["IsAlone"] = (d["FamilySize"] == 1).astype(int)
    d["HasCabin"] = d["Cabin"].notna().astype(int)

    # Imputasi nilai kosong
    d["Age"] = d["Age"].fillna(d.groupby(["Title", "Pclass"])["Age"].transform("median"))
    d["Age"] = d["Age"].fillna(d["Age"].median())
    d["Embarked"] = d["Embarked"].fillna(d["Embarked"].mode()[0])
    d["Fare"] = d["Fare"].fillna(d["Fare"].median())

    # Kategorisasi usia & label status
    d["AgeGroup"] = pd.cut(
        d["Age"],
        bins=[0, 12, 18, 35, 60, 100],
        labels=[
            "Anak (0-12)",
            "Remaja (13-18)",
            "Dewasa Muda (19-35)",
            "Dewasa (36-60)",
            "Lansia (60+)",
        ],
    )
    d["Status"] = d["Survived"].map(LABEL)
    return d


def to_X(d):
    X = d[NUM + CAT].copy()
    X["Pclass"] = X["Pclass"].astype(str)
    return X


def build_prep(scale):
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler() if scale else "passthrough", NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
        ]
    )


@st.cache_resource
def train_models(d):
    X, y = to_X(d), d["Survived"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }

    out = {}
    for name, clf in models.items():
        pipe = Pipeline(
            steps=[
                ("prep", build_prep(name == "Logistic Regression")),
                ("clf", clf),
            ]
        )
        pipe.fit(X_tr, y_tr)

        proba = pipe.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(int)
        cv = cross_val_score(pipe, X, y, cv=5, scoring="accuracy")

        out[name] = {
            "pipe": pipe,
            "proba": proba,
            "pred": pred,
            "Akurasi": accuracy_score(y_te, pred),
            "Presisi": precision_score(y_te, pred),
            "Recall": recall_score(y_te, pred),
            "F1": f1_score(y_te, pred),
            "AUC": roc_auc_score(y_te, proba),
            "CV_Mean": cv.mean(),
            "CV_Std": cv.std(),
        }

    return out, y_te


def predict(pipe, row):
    input_df = to_X(pd.DataFrame([row]))
    return float(pipe.predict_proba(input_df)[0, 1])


def infer_title(sex, age, sibsp):
    if sex == "male":
        return "Master" if age < 13 else "Mr"
    return "Miss" if (age < 18 or sibsp == 0) else "Mrs"


def make_row(pclass, sex, age, sibsp, parch):
    fam = sibsp + parch + 1
    return {
        "Pclass": pclass,
        "Sex": sex,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "FamilySize": fam,
        "IsAlone": int(fam == 1),
        "Title": infer_title(sex, age, sibsp),
    }


# ==============================================================================
# PEMUATAN DATA & PELATIHAN MODEL
# ==============================================================================
if os.path.exists(DATA_PATH):
    raw = pd.read_csv(DATA_PATH)
else:
    st.warning("File `train.csv` tidak ditemukan di folder aplikasi. Silakan upload di bawah ini.")
    up = st.file_uploader("Upload train.csv", type="csv")
    if up is None:
        st.stop()
    raw = pd.read_csv(up)

df = engineer(raw)
results, y_te = train_models(df)
best = max(results, key=lambda k: results[k]["AUC"])


# Nama ramah & penjelasan tiap fitur hasil encoding (nama kolom = keluaran OneHotEncoder)
FEATURE_INFO = {
    "Age": (
        "Usia",
        "Umur penumpang. Anak-anak cenderung diprioritaskan naik sekoci, sehingga usia "
        "membantu model membedakan kelompok yang lebih rentan.",
    ),
    "SibSp": (
        "Jumlah saudara/pasangan",
        "Jumlah saudara kandung atau pasangan yang ikut di kapal; menggambarkan besar "
        "kelompok keluarga yang bepergian bersama.",
    ),
    "Parch": (
        "Jumlah orang tua/anak",
        "Jumlah orang tua atau anak yang ikut di kapal; berkaitan dengan penumpang yang "
        "membawa anak atau bepergian bersama orang tua.",
    ),
    "FamilySize": (
        "Ukuran keluarga",
        "Gabungan SibSp + Parch + 1 (termasuk diri sendiri). Membantu model melihat apakah "
        "penumpang sendirian, berkeluarga kecil, atau dalam rombongan besar.",
    ),
    "IsAlone": (
        "Bepergian sendiri",
        "Bernilai 1 jika penumpang tidak membawa keluarga di kapal; ringkasan sederhana dari "
        "ukuran keluarga.",
    ),
    "Pclass_1": (
        "Kelas tiket 1",
        "Penumpang kelas atas; kabinnya umumnya berada di dek yang lebih dekat ke sekoci.",
    ),
    "Pclass_2": (
        "Kelas tiket 2",
        "Penumpang kelas menengah; posisinya berada di antara kelas 1 dan kelas 3.",
    ),
    "Pclass_3": (
        "Kelas tiket 3",
        "Penumpang kelas ekonomi; kabin umumnya di dek bawah dengan jalur ke sekoci yang "
        "lebih jauh.",
    ),
    "Sex_female": (
        "Jenis kelamin: Perempuan",
        "Penumpang perempuan. Prinsip perempuan dan anak-anak didahulukan membuat jenis "
        "kelamin menjadi pembeda yang kuat.",
    ),
    "Sex_male": (
        "Jenis kelamin: Laki-laki",
        "Penumpang laki-laki; sisi lain dari fitur perempuan, sehingga nilai pentingnya "
        "biasanya mirip.",
    ),
    "Title_Mr": (
        "Gelar: Mr",
        "Gelar pria dewasa; menangkap kombinasi jenis kelamin dan usia dewasa sekaligus.",
    ),
    "Title_Mrs": ("Gelar: Mrs", "Gelar perempuan dewasa yang sudah menikah."),
    "Title_Miss": (
        "Gelar: Miss",
        "Gelar perempuan yang belum menikah, termasuk anak perempuan.",
    ),
    "Title_Master": (
        "Gelar: Master",
        "Gelar anak laki-laki; berguna karena sebagian nilai usia pada data asli kosong "
        "dan harus diimputasi.",
    ),
    "Title_Rare": (
        "Gelar: Lainnya",
        "Gelar yang jarang muncul (misalnya Dr, Rev, Col) dan jumlahnya sedikit.",
    ),
}
NUMERIC_FEATURES = ("Age", "SibSp", "Parch", "FamilySize")


def feature_label(name):
    return FEATURE_INFO.get(name, (name, ""))[0]


def importances():
    """Importance Random Forest untuk semua kolom hasil encoding, urut terbesar."""
    rf = results["Random Forest"]["pipe"]
    names = [n.split("__", 1)[1] for n in rf.named_steps["prep"].get_feature_names_out()]
    return pd.Series(
        rf.named_steps["clf"].feature_importances_, index=names
    ).sort_values(ascending=False)


def top_features(n=12):
    return importances().head(n)


def feature_pattern(name):
    """Pola fitur pada data (selamat vs tidak) agar arah pengaruhnya terlihat."""
    if name in NUMERIC_FEATURES:
        m = df.groupby("Survived")[name].mean()
        return f"Rata-rata {m[1]:.1f} (selamat) vs {m[0]:.1f} (tidak selamat)"
    if name == "IsAlone":
        mask = df["IsAlone"] == 1
    else:
        col, val = name.split("_", 1)
        mask = df[col].astype(str) == val
    return f"{df.loc[mask, 'Survived'].mean() * 100:.0f}% selamat dari {int(mask.sum()):,} penumpang"


def feature_value(name, row):
    """Nilai sebuah fitur hasil encoding untuk satu penumpang (dict `row`)."""
    if name in NUM:
        return row[name]
    col, val = name.split("_", 1)
    return int(str(row[col]) == val)


# ==============================================================================
# NAVIGASI SIDEBAR
# ==============================================================================
NAV = [
    (
        "Pengantar",
        [
            ("Beranda", "home"),
            ("Tentang Dataset", "database"),
            ("Eksplorasi Data (EDA)", "bar_chart"),
        ],
    ),
    (
        "Pengolahan & Model",
        [
            ("Preprocessing", "tune"),
            ("Modelling & Evaluasi", "model_training"),
        ],
    ),
    (
        "Penerapan",
        [
            ("Simulasi Prediksi", "person_search"),
            ("Kesimpulan & Saran", "task_alt"),
        ],
    ),
]

st.session_state.setdefault("page", "Beranda")

with st.sidebar:
    st.markdown(
        '<div class="nav-brand"><span class="nav-mark">🚢</span>'
        "<div><b>Titanic Survival</b><small>Analisis &amp; prediksi</small></div></div>",
        unsafe_allow_html=True,
    )

    for section_label, items in NAV:
        st.markdown(
            f'<div class="nav-title">{section_label}</div>',
            unsafe_allow_html=True,
        )

        for label, icon in items:
            active = st.session_state["page"] == label
            clicked = st.button(
                label,
                key=f"nav_{label}",
                icon=f":material/{icon}:",
                type="primary" if active else "secondary",
            )

            if clicked:
                st.session_state["page"] = label
                st.rerun()

    st.markdown('<div class="nav-title">Tampilan</div>', unsafe_allow_html=True)
    if st.button(
        "Mode gelap" if LIGHT else "Mode terang",
        key="nav_theme",
        icon=":material/dark_mode:" if LIGHT else ":material/light_mode:",
    ):
        st.session_state["light_mode"] = not LIGHT
        st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    st.divider()
    st.markdown(
        '<div class="nav-foot">'
        "Tugas Machine Learning - Kelompok 6<br>"
        "Informatika, Universitas Pamulang"
        "</div>",
        unsafe_allow_html=True,
    )

page = st.session_state["page"]


# ==============================================================================
# HALAMAN 1: BERANDA
# ==============================================================================
if page == "Beranda":
    st.markdown(
        f'<div class="hero" style="background-image:url({image_src()})">'
        '<div class="hero-body">'
        "<h1>Prediksi Keselamatan Penumpang Titanic</h1>"
        "<p>Eksplorasi data, bandingkan model machine learning, dan simulasikan: "
        "apakah seorang penumpang akan selamat dari tragedi 15 April 1912?</p>"
        "</div></div>",
        unsafe_allow_html=True,
    )

    k = st.columns(4)
    k[0].metric("Total Penumpang", f"{len(df):,}")
    k[1].metric("Selamat", f"{int(df.Survived.sum()):,}")
    k[2].metric("Tingkat Keselamatan", f"{df.Survived.mean() * 100:.1f}%")
    k[3].metric(f"Akurasi ({best})", f"{results[best]['Akurasi'] * 100:.1f}%")

    section("Latar belakang")
    st.markdown(
        card(
            "📖",
            "Mengapa data ini penting",
            "RMS Titanic tenggelam setelah menabrak gunung es dalam pelayaran perdananya. "
            "Kapal tidak membawa sekoci yang cukup untuk semua penumpang, sehingga peluang "
            "selamat sangat dipengaruhi oleh faktor seperti jenis kelamin, kelas tiket, dan usia. "
            "Aplikasi ini mempelajari pola tersebut dari data nyata.",
        ),
        unsafe_allow_html=True,
    )

    f = df.groupby("Sex").Survived.mean() * 100
    p = df.groupby("Pclass").Survived.mean() * 100
    kid = df[df.Age <= 12].Survived.mean() * 100

    section("Temuan cepat", "Pola utama yang muncul dari data penumpang.")
    i = st.columns(3)
    i[0].markdown(
        card(
            "👩",
            "Jenis kelamin",
            f'Perempuan selamat <b>{f["female"]:.0f}%</b>, '
            f'laki-laki hanya <b>{f["male"]:.0f}%</b>.',
        ),
        unsafe_allow_html=True,
    )
    i[1].markdown(
        card(
            "🎫",
            "Kelas tiket",
            f"Kelas 1 selamat <b>{p[1]:.0f}%</b>, Kelas 2 <b>{p[2]:.0f}%</b>, "
            f"sedangkan Kelas 3 hanya <b>{p[3]:.0f}%</b>.",
        ),
        unsafe_allow_html=True,
    )
    i[2].markdown(
        card(
            "🧒",
            "Usia",
            f"Anak usia ≤12 tahun punya tingkat keselamatan <b>{kid:.0f}%</b>, di atas rata-rata.",
        ),
        unsafe_allow_html=True,
    )

    section("Cara menggunakan")
    s = st.columns(3)
    s[0].markdown(
        card("1", "Jelajahi", "Buka <b>Eksplorasi Data (EDA)</b> untuk melihat pola keselamatan."),
        unsafe_allow_html=True,
    )
    s[1].markdown(
        card("2", "Evaluasi", "Lihat <b>Modelling &amp; Evaluasi</b> untuk membandingkan algoritma."),
        unsafe_allow_html=True,
    )
    s[2].markdown(
        card("3", "Simulasikan", "Isi form di <b>Simulasi Prediksi</b> dan lihat peluang selamat."),
        unsafe_allow_html=True,
    )


# ==============================================================================
# HALAMAN 2: TENTANG DATASET
# ==============================================================================
elif page == "Tentang Dataset":
    page_header(
        "Tentang Dataset",
        "Sumber data: Titanic <code>train.csv</code> (Kaggle). Setiap baris merepresentasikan "
        "satu penumpang, dan kolom <code>Survived</code> adalah variabel target yang diprediksi.",
    )

    k = st.columns(3)
    k[0].metric("Jumlah Baris", f"{len(raw):,}")
    k[1].metric("Jumlah Kolom", f"{raw.shape[1]}")
    k[2].metric("Target", "Survived (0/1)")

    section("Kamus data", "Arti setiap kolom pada dataset mentah.")
    cols = [
        "PassengerId", "Survived", "Pclass", "Name", "Sex", "Age",
        "SibSp", "Parch", "Ticket", "Fare", "Cabin", "Embarked",
    ]
    descs = [
        "ID unik penumpang",
        "0 = Tidak selamat, 1 = Selamat",
        "Kelas tiket (1 = Atas, 2 = Menengah, 3 = Ekonomi)",
        "Nama lengkap penumpang",
        "Jenis kelamin (male / female)",
        "Usia penumpang (tahun)",
        "Jumlah saudara kandung / pasangan di kapal",
        "Jumlah orang tua / anak di kapal",
        "Nomor tiket",
        "Tarif tiket penumpang",
        "Nomor kabin",
        "Pelabuhan keberangkatan (C / Q / S)",
    ]
    dic = pd.DataFrame(
        {
            "Kolom": cols,
            "Keterangan": descs,
            "Tipe": [str(raw[c].dtype) if c in raw else "-" for c in cols],
        }
    )
    show_table(dic)

    section("Distribusi target")
    vc = df.Status.value_counts().reset_index()
    vc.columns = ["Status", "Jumlah"]
    fig = px.pie(
        vc,
        names="Status",
        values="Jumlah",
        hole=0.5,
        color="Status",
        color_discrete_map=COLOR,
        title="Distribusi Target Keselamatan",
    )
    c1, c2 = st.columns([3, 2], gap="large")
    c1.plotly_chart(style_chart(fig, 340), use_container_width=True)
    c2.markdown(
        card(
            "⚖️",
            "Kelas target cukup seimbang",
            f"Dari <b>{len(df):,}</b> penumpang, <b>{int(df.Survived.sum()):,}</b> "
            f"({df.Survived.mean() * 100:.1f}%) selamat dan <b>{int((df.Survived == 0).sum()):,}</b> "
            f"({(1 - df.Survived.mean()) * 100:.1f}%) tidak selamat. "
            "Karena itu data dibagi dengan <i>stratified split</i> agar proporsi kelas "
            "tetap sama pada data latih dan data uji.",
        ),
        unsafe_allow_html=True,
    )


# ==============================================================================
# HALAMAN 3: EKSPLORASI DATA (EDA)
# ==============================================================================
elif page == "Eksplorasi Data (EDA)":
    page_header(
        "Eksplorasi Data (EDA)",
        "Telusuri pola keselamatan berdasarkan kelas, jenis kelamin, usia, dan tarif tiket.",
    )

    with st.expander("🔎 Filter data", expanded=False):
        fc = st.columns(2)
        cls = fc[0].multiselect("Kelas", [1, 2, 3], default=[1, 2, 3])
        sx = fc[1].multiselect("Jenis kelamin", ["male", "female"], default=["male", "female"])

    d = df[df.Pclass.isin(cls) & df.Sex.isin(sx)]
    if d.empty:
        st.error("Tidak ada data yang cocok dengan filter tersebut.")
        st.stop()

    st.caption(f"Menampilkan {len(d):,} dari {len(df):,} penumpang")

    t1, t2, t3, t4 = st.tabs(
        ["Ringkasan", "Faktor Keselamatan", "Usia & Tarif", "Korelasi"]
    )

    with t1:
        a, b = st.columns([3, 2], gap="medium")
        with a:
            st.markdown("**Cuplikan data mentah**")
            show_table(raw.head(10), nowrap=True)

        with b:
            miss = raw.isna().sum()
            miss = miss[miss > 0].reset_index()
            miss.columns = ["Kolom", "Missing"]
            miss["Persen"] = (miss.Missing / len(raw) * 100).round(1)
            fig = px.bar(
                miss,
                x="Kolom",
                y="Persen",
                text="Persen",
                title="Persentase Missing Value (Data Mentah)",
                color_discrete_sequence=[T["blue"]],
            )
            st.plotly_chart(style_chart(fig, 320), use_container_width=True)

        st.markdown(
            '<div class="preprocess-note">'
            'Nilai kosong pada <code>Age</code> diisi menggunakan median per Title &amp; Pclass, '
            '<code>Embarked</code> dengan modus, dan <code>Cabin</code> dikonversi '
            'menjadi fitur biner <code>HasCabin</code>.'
            '</div>',
            unsafe_allow_html=True,
        )
        st.markdown("**Statistik deskriptif**")
        show_table(
            d[["Age", "Fare", "SibSp", "Parch", "FamilySize"]].describe().round(2),
            index=True,
        )

    with t2:
        opts = {
            "Jenis Kelamin": "Sex",
            "Kelas Tiket": "Pclass",
            "Pelabuhan": "Embarked",
            "Gelar (Title)": "Title",
            "Kelompok Usia": "AgeGroup",
            "Ukuran Keluarga": "FamilySize",
        }
        lab = st.selectbox("Faktor yang dianalisis", list(opts))
        col = opts[lab]

        g = d.groupby(col, observed=True).Survived.agg(["mean", "count"]).reset_index()
        g[col] = g[col].astype(str)
        g["Persentase"] = (g["mean"] * 100).round(1)

        c1, c2 = st.columns(2)
        fig1 = px.bar(
            g,
            x=col,
            y="Persentase",
            text=g.Persentase.astype(str) + "%",
            hover_data=["count"],
            title=f"Tingkat Keselamatan menurut {lab}",
            color_discrete_sequence=[T["teal"]],
        )
        fig1.update_layout(yaxis_range=[0, 105])
        c1.plotly_chart(style_chart(fig1), use_container_width=True)

        cnt = (
            d.assign(**{col: d[col].astype(str)})
            .groupby([col, "Status"], observed=True)
            .size()
            .reset_index(name="Jumlah")
        )
        fig2 = px.bar(
            cnt,
            x=col,
            y="Jumlah",
            color="Status",
            barmode="group",
            color_discrete_map=COLOR,
            title=f"Jumlah Penumpang menurut {lab}",
        )
        c2.plotly_chart(style_chart(fig2), use_container_width=True)

        hm = (
            d.pivot_table(
                index="Sex", columns="Pclass", values="Survived", aggfunc="mean"
            )
            * 100
        )
        fig3 = px.imshow(
            hm.round(0),
            text_auto=True,
            color_continuous_scale="Teal",
            aspect="auto",
            title="Keselamatan (%) berdasarkan Jenis Kelamin × Kelas",
        )
        fig3.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_chart(fig3, 280), use_container_width=True)


    with t3:
        st.markdown("**Tingkat keselamatan berdasarkan usia dan tarif tiket**")

        c1, c2 = st.columns(2, gap="large")

        # Grafik 1: Tingkat keselamatan berdasarkan usia
        with c1:
            age_data = (
                d.groupby("AgeGroup", observed=True)["Survived"]
                .agg(["mean", "count"])
                .reset_index()
            )

            age_data["Kelompok Usia"] = age_data["AgeGroup"].astype(str)
            age_data["Persentase"] = (age_data["mean"] * 100).round(1)

            fig_age = px.bar(
                age_data,
                x="Kelompok Usia",
                y="Persentase",
                text=age_data["Persentase"].apply(lambda x: f"{x:.0f}%"),
                hover_data={"count": True, "Persentase": True},
                title="Tingkat Keselamatan Berdasarkan Usia",
                color_discrete_sequence=[T["teal"]],
            )

            fig_age.update_layout(
                yaxis_title="Penumpang Selamat (%)",
                xaxis_title="Kelompok Usia",
                yaxis_range=[0, 100],
                showlegend=False,
            )

            c1.plotly_chart(
                style_chart(fig_age, 380),
                use_container_width=True,
            )

        # Grafik 2: Tingkat keselamatan berdasarkan tarif tiket
        with c2:
            fare_data = d.copy()

            fare_data["Kelompok Tarif"] = pd.cut(
                fare_data["Fare"],
                bins=[-1, 10, 30, 100, float("inf")],
                labels=[
                    "Murah (£0-10)",
                    "Menengah (£10-30)",
                    "Tinggi (£30-100)",
                    "Sangat Tinggi (>£100)",
                ],
            )

            fare_summary = (
                fare_data.groupby("Kelompok Tarif", observed=True)["Survived"]
                .agg(["mean", "count"])
                .reset_index()
            )

            fare_summary["Persentase"] = (
                fare_summary["mean"] * 100
            ).round(1)

            fig_fare = px.bar(
                fare_summary,
                x="Kelompok Tarif",
                y="Persentase",
                text=fare_summary["Persentase"].apply(
                    lambda x: f"{x:.0f}%"
                ),
                hover_data={"count": True, "Persentase": True},
                title="Tingkat Keselamatan Berdasarkan Tarif",
                color_discrete_sequence=[T["brass"]],
            )

            fig_fare.update_layout(
                yaxis_title="Penumpang Selamat (%)",
                xaxis_title="Kelompok Tarif",
                yaxis_range=[0, 100],
                showlegend=False,
            )

            c2.plotly_chart(
                style_chart(fig_fare, 380),
                use_container_width=True,
            )

        st.info(
            "Grafik menunjukkan persentase penumpang yang selamat "
            "pada setiap kelompok usia dan tarif tiket. "
            "Angka dihitung berdasarkan data yang sedang difilter."
        )


    with t4:
        corr_cols = [
            "Survived", "Pclass", "SexCode", "Age", "SibSp",
            "Parch", "Fare", "FamilySize", "IsAlone", "HasCabin",
        ]

        c = d.assign(
            SexCode=(d.Sex == "female").astype(int)
        )[corr_cols].corr()


        # Nama variabel agar mudah dipahami pengguna
        nama_grafik = {
            "Survived": "Status Keselamatan",
            "Pclass": "Kelas Tiket",
            "SexCode": "Jenis Kelamin",
            "Age": "Usia",
            "SibSp": "Saudara/Pasangan",
            "Parch": "Orang Tua/Anak",
            "Fare": "Tarif Tiket",
            "FamilySize": "Ukuran Keluarga",
            "IsAlone": "Bepergian Sendiri",
            "HasCabin": "Informasi Kabin",
        }

        # Mengubah nama hanya untuk tampilan grafik
        c_plot = c.rename(
            index=nama_grafik,
            columns=nama_grafik,
        )

        fig = px.imshow(
            c_plot,
            text_auto=".2f",
            zmin=-1,
            zmax=1,
            color_continuous_scale="RdBu_r",
            title="Hubungan Antar Faktor Penumpang Titanic",
            labels={
                "x": "Faktor Penumpang",
                "y": "Faktor Penumpang",
                "color": "Korelasi",
            },
        )

        st.plotly_chart(
            style_chart(fig, 520),
            use_container_width=True,
            key="correlation_heatmap",
        )


        # KETERANGAN KORELASI
        st.markdown("### Memahami Hasil Korelasi")

        st.info(
            "Korelasi menunjukkan hubungan antara dua variabel. "
            "Nilainya berkisar dari -1 sampai +1. "
            "Nilai positif menunjukkan hubungan searah, sedangkan "
            "nilai negatif menunjukkan hubungan berlawanan."
        )

        hasil = c["Survived"].drop("Survived")

        keterangan = pd.DataFrame({
            "Faktor": hasil.index,
            "Correlation": hasil.values,
        })

        keterangan["Classification"] = (
            keterangan["Correlation"].abs().apply(
                lambda x:
                    "Very Weak" if x < 0.20 else
                    "Weak" if x < 0.40 else
                    "Moderate" if x < 0.60 else
                    "Strong" if x < 0.80 else
                    "Very Strong"
            )
        )

        keterangan["Arah Hubungan"] = (
            keterangan["Correlation"].apply(
                lambda x:
                    "Positif (searah)" if x > 0 else
                    "Negatif (berlawanan)" if x < 0 else
                    "Tidak ada arah hubungan"
            )
        )

        nama_fitur = {
            "Pclass": "Kelas tiket",
            "SexCode": "Jenis kelamin",
            "Age": "Usia",
            "SibSp": "Jumlah saudara/pasangan",
            "Parch": "Jumlah orang tua/anak",
            "Fare": "Tarif tiket",
            "FamilySize": "Ukuran keluarga",
            "IsAlone": "Bepergian sendiri",
            "HasCabin": "Ketersediaan data kabin",
        }

        keterangan["Faktor"] = keterangan["Faktor"].map(nama_fitur)
        keterangan["Correlation"] = keterangan["Correlation"].round(2)

        keterangan = keterangan.sort_values(
            "Correlation",
            key=lambda x: x.abs(),
            ascending=False,
        )

        st.markdown(
            "**Hubungan setiap faktor dengan keselamatan penumpang:**"
        )

        show_table(keterangan)

        st.markdown("**Penjelasan klasifikasi:**")

        st.markdown(
            """
            - **Very Weak:** Hubungan sangat lemah.
            - **Weak:** Hubungan lemah.
            - **Moderate:** Hubungan sedang.
            - **Strong:** Hubungan kuat.
            - **Very Strong:** Hubungan sangat kuat.

            **Arah hubungan:**
            - Positif (+): Kedua variabel cenderung bergerak searah.
            - Negatif (-): Kedua variabel cenderung bergerak berlawanan.

            **Catatan:** Korelasi menunjukkan hubungan, bukan sebab-akibat.
            Hasil mengikuti data yang sedang difilter.
            """
        )


# ==============================================================================
# HALAMAN 4: PREPROCESSING
# ==============================================================================
elif page == "Preprocessing":
    page_header(
        "Preprocessing",
        "Tahapan pembersihan dan rekayasa fitur sebelum data masuk ke model.",
    )

    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.markdown(
            '<ol class="steps">'
            "<li><b>Ekstraksi Title</b> dari kolom <code>Name</code> "
            "(<code>Mr</code>, <code>Mrs</code>, <code>Miss</code>, <code>Master</code>, <code>Rare</code>).</li>"
            "<li><b>Imputasi Age</b> menggunakan nilai median berdasarkan kombinasi "
            "<code>Title</code> &amp; <code>Pclass</code>.</li>"
            "<li><b>Imputasi Embarked</b> menggunakan modus dan <b>Fare</b> menggunakan median "
            "(untuk kelengkapan data &amp; EDA; kedua kolom ini tidak dipakai sebagai fitur model).</li>"
            "<li><b>Transformasi Cabin</b> menjadi fitur biner <code>HasCabin</code> "
            "karena ±77% datanya kosong.</li>"
            "<li><b>Rekayasa fitur baru:</b> <code>FamilySize = SibSp + Parch + 1</code> "
            "dan <code>IsAlone</code>.</li>"
            "<li><b>Encoding &amp; Scaling:</b> <i>One-Hot Encoding</i> untuk fitur kategorik; "
            "<i>StandardScaler</i> khusus untuk Logistic Regression.</li>"
            "<li><b>Pembagian data:</b> 80% data latih dan 20% data uji (<i>stratified split</i>).</li>"
            "</ol>",
            unsafe_allow_html=True,
        )

    with c2:
        before = raw[["Age", "Cabin", "Embarked", "Fare"]].isna().sum()
        after = df[["Age", "Embarked", "Fare"]].isna().sum().reindex(before.index).fillna(0)
        cmp = pd.DataFrame(
            {"Kolom": before.index, "Sebelum": before.values, "Sesudah": after.values}
        ).melt("Kolom", var_name="Tahap", value_name="Missing")

        fig = px.bar(
            cmp,
            x="Kolom",
            y="Missing",
            color="Tahap",
            barmode="group",
            title="Perbandingan Missing Value",
            color_discrete_sequence=[T["coral"], T["teal"]],
        )
        st.plotly_chart(style_chart(fig, 330), use_container_width=True)

    st.caption("Catatan: Kolom Cabin tidak diimputasi secara langsung, melainkan diekstrak menjadi fitur HasCabin.")
    section("Hasil rekayasa fitur", "Sepuluh baris pertama setelah preprocessing.")
    prev = df[["Name", "Sex", "Age", "AgeGroup", "FamilySize", "IsAlone", "HasCabin"]].head(10).copy()
    prev["Sex"] = prev["Sex"].map({"male": "Laki-laki", "female": "Perempuan"})
    show_table(prev.rename(columns={"Sex": "Gender"}), nowrap=True)
    st.markdown(
        f'<div class="feature-note">Fitur akhir yang digunakan model: '
        f'{escape(", ".join(NUM + CAT))}</div>',
        unsafe_allow_html=True,
    )


# ==============================================================================
# HALAMAN 5: MODELLING & EVALUASI
# ==============================================================================
elif page == "Modelling & Evaluasi":
    page_header(
        "Modelling &amp; Evaluasi",
        "Data dibagi menjadi 80% latih / 20% uji (stratified). "
        "Cross-validation 5-fold dihitung menggunakan keseluruhan dataset.",
    )

    metrics_list = ["Akurasi", "Presisi", "Recall", "F1", "AUC", "CV_Mean", "CV_Std"]
    tab = pd.DataFrame(
        {k: {m: v[m] for m in metrics_list} for k, v in results.items()}
    ).T.round(3)

    mb = results[best]
    k = st.columns(4)
    k[0].metric("Model terbaik (AUC)", best)
    k[1].metric("Akurasi", f"{mb['Akurasi'] * 100:.1f}%")
    k[2].metric("F1-Score", f"{mb['F1']:.2f}")
    k[3].metric("ROC-AUC", f"{mb['AUC']:.2f}")

    section("Perbandingan model", "Nilai tertinggi pada tiap metrik ditandai.")
    show_table(
        tab,
        index=True,
        styled=tab.style.format("{:.3f}").highlight_max(
            subset=["Akurasi", "Presisi", "Recall", "F1", "AUC", "CV_Mean"],
            color=T["hi"],
        ),
    )

    section("Kurva ROC & Confusion Matrix")
    c1, c2 = st.columns(2, gap="medium")

    with c1:
        fig_roc = go.Figure()
        for k, v in results.items():
            fpr, tpr, _ = roc_curve(y_te, v["proba"])
            fig_roc.add_scatter(
                x=fpr, y=tpr, name=f"{k} (AUC {v['AUC']:.2f})", mode="lines"
            )
        fig_roc.add_scatter(
            x=[0, 1], y=[0, 1], line=dict(dash="dash", color="gray"), name="Acak"
        )
        fig_roc.update_layout(
            title="Kurva ROC",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
        )
        st.plotly_chart(style_chart(fig_roc, 400), use_container_width=True)

    with c2:
        sel = st.selectbox(
            "Pilih model untuk Confusion Matrix",
            list(results),
            index=list(results).index(best),
        )
        cm = confusion_matrix(y_te, results[sel]["pred"])
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            color_continuous_scale="Blues",
            x=["Pred: Tidak", "Pred: Selamat"],
            y=["Aktual: Tidak", "Aktual: Selamat"],
            title=f"Confusion Matrix · {sel}",
        )
        fig_cm.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_chart(fig_cm, 340), use_container_width=True)

    section("Fitur paling berpengaruh", "Peringkat 12 fitur teratas menurut Random Forest.")
    imp = top_features(12)
    imp_plot = (imp.iloc[::-1] * 100).rename(index=feature_label)
    fig_imp = px.bar(
        imp_plot,
        orientation="h",
        text_auto=".1f",
        title="12 Fitur Paling Berpengaruh (Random Forest)",
        color_discrete_sequence=[T["brass"]],
    )
    fig_imp.update_layout(showlegend=False, xaxis_title="Importance (%)", yaxis_title="")
    st.plotly_chart(style_chart(fig_imp, 480), use_container_width=True)

    top3 = imp.head(3)
    st.markdown(
        f"""
**Cara membaca grafik.** Importance menunjukkan seberapa besar kontribusi sebuah fitur dalam
memisahkan penumpang selamat dan tidak selamat di seluruh pohon Random Forest (total semua
fitur = 100%). Tiga fitur teratas, **{feature_label(top3.index[0])}**, **{feature_label(top3.index[1])}**,
dan **{feature_label(top3.index[2])}**, menyumbang **{top3.sum() * 100:.0f}%**, sedangkan
12 fitur teratas menyumbang **{imp.sum() * 100:.0f}%**.

- **Bukan arah pengaruh.** Importance hanya menunjukkan seberapa penting, bukan apakah fitur
  menaikkan atau menurunkan peluang selamat. Arahnya bisa dilihat pada kolom *Pola pada data*.
- **Fitur kategorik terpecah.** Jenis kelamin, kelas tiket, dan gelar diubah menjadi beberapa
  kolom One-Hot, sehingga pengaruh satu variabel terbagi ke beberapa batang (misalnya
  Perempuan dan Laki-laki).
- **Cenderung condong ke fitur numerik.** Importance berbasis impurity biasanya lebih tinggi
  untuk fitur numerik kontinu seperti usia, jadi sebaiknya dibaca bersama hasil EDA.
"""
    )

    show_table(
        pd.DataFrame(
            [
                {
                    "#": i,
                    "Fitur": feature_label(n),
                    "Penting (%)": round(v * 100, 1),
                    "Penjelasan": FEATURE_INFO[n][1],
                    "Pola pada data": feature_pattern(n),
                }
                for i, (n, v) in enumerate(imp.items(), 1)
            ]
        )
    )


# ==============================================================================
# HALAMAN 6: SIMULASI PREDIKSI
# ==============================================================================
elif page == "Simulasi Prediksi":
    page_header(
        "Simulasi Prediksi",
        "Masukkan profil penumpang hipotetis untuk melihat estimasi peluang keselamatannya.",
    )

    DEFAULTS = {
        "f_name": "Penumpang A",
        "f_pclass": 3,
        "f_sex": "male",
        "f_age": 28,
        "f_sibsp": 0,
        "f_parch": 0,
    }

    PRESETS = {
        "Kustom": {},
        "Jack Dawson (terinspirasi film)": {
            "f_name": "Jack",
            "f_pclass": 3,
            "f_sex": "male",
            "f_age": 20,
            "f_sibsp": 0,
            "f_parch": 0,
        },
        "Rose DeWitt Bukater (terinspirasi film)": {
            "f_name": "Rose",
            "f_pclass": 1,
            "f_sex": "female",
            "f_age": 17,
            "f_sibsp": 0,
            "f_parch": 1,
        },
    }

    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)

    def apply_preset():
        st.session_state.update(PRESETS[st.session_state["preset"]])

    top12 = top_features(12)
    chips = "".join(f"<span>{escape(feature_label(n))}</span>" for n in top12.index)
    st.markdown(
        card(
            "🧩",
            "Fitur yang dipakai simulasi",
            "Isian di bawah mengikuti <b>12 fitur paling berpengaruh</b> pada model Random Forest "
            "(lihat halaman <i>Modelling &amp; Evaluasi</i>):"
            f'<div class="tags">{chips}</div>'
            "Fitur turunan seperti gelar, ukuran keluarga, dan status bepergian sendiri "
            "dihitung otomatis dari isian Anda.",
        ),
        unsafe_allow_html=True,
    )
    st.write("")

    st.selectbox(
        "Mulai dari skenario",
        list(PRESETS),
        key="preset",
        on_change=apply_preset,
    )

    with st.form("sim"):
        a, b, c = st.columns(3)
        name = a.text_input("Nama", key="f_name")
        pclass = b.selectbox(
            "Kelas tiket",
            [1, 2, 3],
            key="f_pclass",
            format_func=lambda x: {1: "1 (Atas)", 2: "2 (Menengah)", 3: "3 (Ekonomi)"}[x],
        )
        sex = c.radio(
            "Jenis kelamin",
            ["male", "female"],
            key="f_sex",
            horizontal=True,
            format_func=lambda x: "Laki-laki" if x == "male" else "Perempuan",
        )

        a, b, c = st.columns(3)
        age = a.slider("Usia", 1, 80, key="f_age")
        sibsp = b.number_input("Saudara/pasangan di kapal", 0, 8, key="f_sibsp")
        parch = c.number_input("Orang tua/anak di kapal", 0, 6, key="f_parch")

        mname = st.selectbox("Model", list(results), index=list(results).index(best))

        go_btn = st.form_submit_button("🔮 Prediksi", type="primary")

    if go_btn:
        pipe = results[mname]["pipe"]
        row = make_row(pclass, sex, age, sibsp, parch)
        prob = predict(pipe, row)
        ok = prob >= 0.5

        st.markdown(
            f'<div class="result {"ok" if ok else "bad"}">'
            f'<div><p class="verdict">{"✅" if ok else "⚠️"} {escape(name or "Penumpang")}: '
            f"kemungkinan {LABEL[int(ok)].lower()}</p>"
            f'<p class="sub">Peluang selamat menurut model {mname}</p></div>'
            f'<div class="pct">{prob * 100:.1f}%</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

        st.write("")
        c1, c2 = st.columns(2, gap="medium")

        with c1:
            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob * 100,
                    number={"suffix": "%", "font": {"color": T["ink"]}},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": T["ink"], "thickness": 0.28},
                        "steps": [
                            {"range": [0, 35], "color": T["coral_a"]},
                            {"range": [35, 65], "color": T["brass_a"]},
                            {"range": [65, 100], "color": T["teal_a"]},
                        ],
                    },
                )
            )
            gauge.update_layout(title="Peluang Selamat")
            st.plotly_chart(style_chart(gauge, 330), use_container_width=True)

        with c2:
            sc = [
                {
                    "Kelas": f"Kelas {k}",
                    "Gender": "Laki-laki" if s == "male" else "Perempuan",
                    "Peluang": predict(
                        pipe, make_row(k, s, age, sibsp, parch)
                    )
                    * 100,
                }
                for k in (1, 2, 3)
                for s in ("male", "female")
            ]
            fig_sc = px.bar(
                pd.DataFrame(sc),
                x="Kelas",
                y="Peluang",
                color="Gender",
                barmode="group",
                text_auto=".0f",
                title="Simulasi: Bagaimana Jika Kelas & Gender Berbeda?",
                color_discrete_sequence=[T["blue"], T["brass"]],
            )
            fig_sc.update_layout(yaxis_range=[0, 105])
            st.plotly_chart(style_chart(fig_sc, 330), use_container_width=True)

        grp = df[(df.Pclass == pclass) & (df.Sex == sex)]
        age_cat = pd.cut(
            [age], [0, 12, 18, 35, 60, 100], labels=df.AgeGroup.cat.categories
        )[0]
        kid = df[df.AgeGroup == age_cat]

        m = st.columns(3)
        m[0].metric(
            "Grup serupa (kelas & gender)",
            f"{grp.Survived.mean() * 100:.0f}%",
            f"{len(grp)} penumpang",
            delta_color="off",
        )
        m[1].metric(
            "Grup usia serupa",
            f"{kid.Survived.mean() * 100:.0f}%",
            f"{len(kid)} penumpang",
            delta_color="off",
        )
        m[2].metric(
            "Rata-rata semua penumpang",
            f"{df.Survived.mean() * 100:.0f}%",
        )

        section(
            "Nilai 12 fitur untuk penumpang ini",
            "Nilai yang dimasukkan ke model, diurutkan dari fitur paling berpengaruh.",
        )
        rows = []
        for rank, (fname, w) in enumerate(top12.items(), 1):
            v = feature_value(fname, row)
            rows.append(
                {
                    "#": rank,
                    "Fitur": feature_label(fname),
                    "Nilai penumpang": v if fname in NUMERIC_FEATURES else ("Ya" if v else "Tidak"),
                    "Penting (%)": round(w * 100, 1),
                }
            )
        show_table(pd.DataFrame(rows))
        st.write("")

        st.caption(
            f"Gelar otomatis: **{row['Title']}** · Ukuran keluarga: **{row['FamilySize']}** · "
            "Hasil ini merupakan simulasi edukatif berdasarkan pola data historis, bukan kepastian."
        )


# ==============================================================================
# HALAMAN 7: KESIMPULAN & SARAN
# ==============================================================================
else:
    page_header(
        "Kesimpulan &amp; Saran",
        "Ringkasan temuan dari analisis data dan perbandingan model, serta langkah pengembangan berikutnya.",
    )

    m = results[best]
    sx = df.groupby("Sex").Survived.mean() * 100
    pc = df.groupby("Pclass").Survived.mean() * 100
    kid = df[df.Age <= 12].Survived.mean() * 100

    top = top_features(3)

    section("Kesimpulan")
    st.markdown(
        f"""
1. Dari **{len(df):,}** penumpang Titanic pada dataset, hanya **{df.Survived.mean() * 100:.1f}%** yang selamat.
2. **Jenis kelamin** merupakan faktor paling menentukan: perempuan selamat **{sx['female']:.0f}%**, sedangkan laki-laki hanya **{sx['male']:.0f}%**.
3. **Kelas tiket** berpengaruh signifikan: tingkat keselamatan Kelas 1 mencapai **{pc[1]:.0f}%**, Kelas 2 sebesar **{pc[2]:.0f}%**, dan Kelas 3 hanya **{pc[3]:.0f}%**. Kelompok anak usia ≤12 tahun juga memiliki tingkat keselamatan lebih tinggi (**{kid:.0f}%**).
4. Model terbaik adalah **{best}** dengan akurasi **{m['Akurasi'] * 100:.1f}%**, F1-Score **{m['F1']:.2f}**, dan ROC-AUC **{m['AUC']:.2f}** pada data uji (CV 5-fold: {m['CV_Mean'] * 100:.1f}% ± {m['CV_Std'] * 100:.1f}).
5. Tiga fitur paling berpengaruh menurut Random Forest: {', '.join(f'`{feature_label(t)}`' for t in top.index)}.
"""
    )

    section("Saran")
    a, b, c = st.columns(3, gap="medium")

    a.markdown(
        card(
            "🔧",
            "Pengembangan model",
            "<ul>"
            "<li>Lakukan <i>hyperparameter tuning</i> (GridSearchCV / Optuna).</li>"
            "<li>Tambahkan fitur baru seperti deck kabin, ukuran grup tiket, dan interaksi <code>Sex × Pclass</code>.</li>"
            "<li>Eksplorasi algoritma XGBoost, LightGBM, atau <i>ensemble voting</i>.</li>"
            "<li>Sesuaikan ambang batas (<i>threshold</i>) keputusan sesuai kebutuhan.</li>"
            "</ul>",
        ),
        unsafe_allow_html=True,
    )

    b.markdown(
        card(
            "📦",
            "Pengolahan data",
            "<ul>"
            "<li>Dataset hanya terdiri dari 891 baris, sehingga hasil dapat bervariasi pada sampel lain.</li>"
            "<li>Manfaatkan file <code>test.csv</code> untuk pengujian eksternal.</li>"
            "<li>Evaluasi potensi bias serta metode imputasi pada <code>Age</code> dan <code>Cabin</code>.</li>"
            "</ul>",
        ),
        unsafe_allow_html=True,
    )

    c.markdown(
        card(
            "🚀",
            "Penerapan aplikasi",
            "<ul>"
            "<li>Tambahkan fitur prediksi massal (<i>batch prediction</i>) melalui unggahan file CSV.</li>"
            "<li>Simpan model terlatih menggunakan <code>joblib</code> atau <code>pickle</code> agar tidak melatih ulang.</li>"
            "<li>Sertakan interpretasi lokal tiap prediksi menggunakan SHAP.</li>"
            "</ul>",
        ),
        unsafe_allow_html=True,
    )

    st.write("")
    st.markdown(
        """<div class="note-box">
        <strong>Catatan:</strong> Model machine learning ini hanya mempelajari korelasi pola
        historis dan tidak menjelaskan hubungan sebab-akibat. Hasil simulasi bersifat edukatif.
        </div>""",
        unsafe_allow_html=True,
    )