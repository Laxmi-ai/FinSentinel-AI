"""
FinSentinel — Streamlit UI (redesigned premium version)
Logic from AI_PROJECT.ipynb — unchanged, only UI improved.
"""

import os
import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="FinSentinel – Financial Sentiment AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# PREMIUM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@300;400;500;600&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, [class*="css"] {
    font-family: 'Outfit', sans-serif;
    -webkit-font-smoothing: antialiased;
}

/* ── BACKGROUND ── */
.stApp {
    background: #060b14;
    background-image:
        radial-gradient(ellipse 80% 50% at 10% 10%, rgba(0,230,160,0.05) 0%, transparent 70%),
        radial-gradient(ellipse 60% 40% at 90% 90%, rgba(56,100,255,0.07) 0%, transparent 60%),
        radial-gradient(ellipse 40% 30% at 50% 50%, rgba(0,0,0,0) 0%, transparent 100%);
}

#MainMenu, footer, header { visibility: hidden; }

.block-container {
    padding: 1.5rem 2rem 3rem !important;
    max-width: 1300px !important;
}

/* ── SCROLLBAR ── */
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(0,230,160,0.2); border-radius: 2px; }

/* ══════════════════════════════════════════
   HERO
══════════════════════════════════════════ */
.hero-wrap {
    position: relative;
    text-align: center;
    padding: 3.5rem 2rem 2.5rem;
    margin-bottom: 2.5rem;
    border-radius: 24px;
    background: linear-gradient(135deg, rgba(0,230,160,0.04) 0%, rgba(56,100,255,0.06) 100%);
    border: 1px solid rgba(255,255,255,0.05);
    overflow: hidden;
}
.hero-wrap::before {
    content: '';
    position: absolute;
    top: -60px; left: -60px;
    width: 220px; height: 220px;
    background: radial-gradient(circle, rgba(0,230,160,0.12) 0%, transparent 70%);
    pointer-events: none;
}
.hero-wrap::after {
    content: '';
    position: absolute;
    bottom: -40px; right: -40px;
    width: 180px; height: 180px;
    background: radial-gradient(circle, rgba(56,100,255,0.10) 0%, transparent 70%);
    pointer-events: none;
}
.hero-eyebrow {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    font-weight: 500;
    letter-spacing: 4px;
    text-transform: uppercase;
    color: #00e6a0;
    background: rgba(0,230,160,0.08);
    border: 1px solid rgba(0,230,160,0.2);
    padding: 0.35rem 1.2rem;
    border-radius: 100px;
    margin-bottom: 1.2rem;
}
.hero-title {
    font-family: 'Outfit', sans-serif;
    font-size: clamp(2.4rem, 5vw, 3.8rem);
    font-weight: 900;
    color: #f0f6ff;
    letter-spacing: -2px;
    line-height: 1;
    margin-bottom: 0.6rem;
}
.hero-title .accent { color: #00e6a0; }
.hero-desc {
    font-size: 1rem;
    color: #4a6070;
    font-weight: 400;
    max-width: 480px;
    margin: 0 auto;
    line-height: 1.6;
}

/* ══════════════════════════════════════════
   METRIC CARDS
══════════════════════════════════════════ */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1rem;
    margin-bottom: 2rem;
}
.kpi-card {
    background: rgba(255,255,255,0.025);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 18px;
    padding: 1.4rem 1.5rem;
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s, transform 0.2s;
}
.kpi-card:hover {
    border-color: rgba(0,230,160,0.2);
    transform: translateY(-2px);
}
.kpi-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: var(--kpi-color, #00e6a0);
    opacity: 0.4;
}
.kpi-num {
    font-family: 'Outfit', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    color: var(--kpi-color, #00e6a0);
    line-height: 1;
    margin-bottom: 0.4rem;
    letter-spacing: -1px;
}
.kpi-lbl {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 2.5px;
    text-transform: uppercase;
    color: #3a5060;
}

/* ══════════════════════════════════════════
   SECTION LABEL
══════════════════════════════════════════ */
.sec-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #3a5060;
    padding-bottom: 0.6rem;
    border-bottom: 1px solid rgba(255,255,255,0.05);
    margin-bottom: 1.2rem;
    display: flex;
    align-items: center;
    gap: 0.6rem;
}
.sec-label::before {
    content: '';
    display: inline-block;
    width: 3px;
    height: 12px;
    background: #00e6a0;
    border-radius: 2px;
    flex-shrink: 0;
}

/* ══════════════════════════════════════════
   INPUT AREA
══════════════════════════════════════════ */
.input-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #4a6070;
    margin-bottom: 0.6rem;
}

.stTextArea textarea {
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 14px !important;
    color: #d0e4f0 !important;
    font-family: 'Outfit', sans-serif !important;
    font-size: 0.98rem !important;
    line-height: 1.65 !important;
    padding: 1rem 1.2rem !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
    caret-color: #00e6a0 !important;
}
.stTextArea textarea:focus {
    border-color: rgba(0,230,160,0.4) !important;
    box-shadow: 0 0 0 3px rgba(0,230,160,0.07) !important;
    outline: none !important;
}
.stTextArea textarea::placeholder { color: #2a3a4a !important; }

/* ══════════════════════════════════════════
   BUTTONS
══════════════════════════════════════════ */
.stButton > button {
    background: linear-gradient(135deg, #00e6a0 0%, #00bf84 100%) !important;
    color: #050c14 !important;
    font-family: 'Outfit', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.3px !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.72rem 1.8rem !important;
    width: 100% !important;
    transition: all 0.2s ease !important;
    cursor: pointer !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 10px 30px rgba(0,230,160,0.3) !important;
    background: linear-gradient(135deg, #05f0a8 0%, #00d491 100%) !important;
}
.stButton > button:active { transform: translateY(0) !important; }

/* secondary / clear buttons */
[data-testid="stButton-secondary"] > button,
.stButton > button[kind="secondary"] {
    background: rgba(255,255,255,0.04) !important;
    color: #4a6070 !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    box-shadow: none !important;
}
.stButton > button[kind="secondary"]:hover {
    background: rgba(255,255,255,0.07) !important;
    color: #c0d0e0 !important;
    box-shadow: none !important;
}

/* ══════════════════════════════════════════
   RESULT BOX
══════════════════════════════════════════ */
.result-wrap {
    border-radius: 20px;
    padding: 2rem 2.2rem;
    margin: 1.5rem 0 1.2rem;
    position: relative;
    overflow: hidden;
}
.result-positive {
    background: linear-gradient(135deg, rgba(0,230,160,0.09) 0%, rgba(0,180,120,0.04) 100%);
    border: 1px solid rgba(0,230,160,0.3);
}
.result-neutral {
    background: linear-gradient(135deg, rgba(80,130,255,0.09) 0%, rgba(60,100,220,0.04) 100%);
    border: 1px solid rgba(80,130,255,0.3);
}
.result-negative {
    background: linear-gradient(135deg, rgba(255,70,70,0.09) 0%, rgba(220,40,40,0.04) 100%);
    border: 1px solid rgba(255,70,70,0.3);
}
.result-inner { display: flex; align-items: center; gap: 1.5rem; }
.result-emoji { font-size: 3rem; line-height: 1; flex-shrink: 0; }
.result-text-block { flex: 1; }
.result-label {
    font-family: 'Outfit', sans-serif;
    font-size: 2.8rem;
    font-weight: 900;
    letter-spacing: -1.5px;
    line-height: 1;
    margin-bottom: 0.3rem;
}
.label-positive { color: #00e6a0; }
.label-neutral  { color: #5082ff; }
.label-negative { color: #ff4646; }
.result-conf-line {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.83rem;
    color: #4a6070;
    display: flex;
    align-items: center;
    gap: 1rem;
}
.conf-pill {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 100px;
    padding: 0.2rem 0.8rem;
    font-size: 0.78rem;
}

/* ══════════════════════════════════════════
   BADGE PILLS
══════════════════════════════════════════ */
.pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    padding: 0.38rem 1rem;
    border-radius: 100px;
    margin-right: 0.5rem;
    letter-spacing: 0.5px;
}
.pill-ok   { background: rgba(0,230,160,0.1);  border: 1px solid rgba(0,230,160,0.35); color: #00e6a0; }
.pill-warn { background: rgba(255,180,0,0.1);  border: 1px solid rgba(255,180,0,0.35); color: #ffb400; }

/* ══════════════════════════════════════════
   PROB BARS
══════════════════════════════════════════ */
.prob-row {
    display: flex;
    align-items: center;
    gap: 1rem;
    margin-bottom: 0.8rem;
}
.prob-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    width: 72px;
    flex-shrink: 0;
}
.prob-bar-bg {
    flex: 1;
    background: rgba(255,255,255,0.04);
    border-radius: 100px;
    height: 8px;
    overflow: hidden;
}
.prob-bar-fill {
    height: 100%;
    border-radius: 100px;
    transition: width 0.5s ease;
}
.prob-pct {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: #4a6070;
    width: 44px;
    text-align: right;
    flex-shrink: 0;
}

/* ══════════════════════════════════════════
   EXPLAIN BOX
══════════════════════════════════════════ */
.explain-box {
    background: rgba(255,255,255,0.025);
    border: 1px solid rgba(255,255,255,0.07);
    border-left: 3px solid #00e6a0;
    border-radius: 0 14px 14px 0;
    padding: 1.2rem 1.5rem;
    font-size: 0.93rem;
    color: #8a9ab0;
    line-height: 1.75;
    margin-top: 0.5rem;
}

/* ══════════════════════════════════════════
   HISTORY ITEMS
══════════════════════════════════════════ */
.hist-item {
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.05);
    border-radius: 12px;
    padding: 0.75rem 1rem;
    margin-bottom: 0.5rem;
    transition: border-color 0.15s;
}
.hist-item:hover { border-color: rgba(255,255,255,0.1); }
.hist-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.73rem;
    font-weight: 600;
    letter-spacing: 1px;
    margin-bottom: 0.25rem;
}
.hist-text {
    color: #3a5060;
    font-size: 0.82rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* ══════════════════════════════════════════
   SIDEBAR
══════════════════════════════════════════ */
[data-testid="stSidebar"] {
    background: rgba(6,11,20,0.97) !important;
    border-right: 1px solid rgba(255,255,255,0.04);
}
[data-testid="stSidebar"] .block-container { padding: 1.5rem 1rem !important; }

.sidebar-logo {
    margin-bottom: 1.5rem;
    padding-bottom: 1.2rem;
    border-bottom: 1px solid rgba(255,255,255,0.05);
}
.sidebar-logo-name {
    font-family: 'Outfit', sans-serif;
    font-size: 1.5rem;
    font-weight: 900;
    color: #f0f6ff;
    letter-spacing: -0.5px;
    line-height: 1;
    margin-bottom: 0.2rem;
}
.sidebar-logo-name .acc { color: #00e6a0; }
.sidebar-logo-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    color: #2a3a4a;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.status-banner {
    border-radius: 12px;
    padding: 0.9rem 1rem;
    margin-bottom: 1.2rem;
    display: flex;
    align-items: flex-start;
    gap: 0.6rem;
}
.status-ok   { background: rgba(0,230,160,0.07); border: 1px solid rgba(0,230,160,0.2); }
.status-err  { background: rgba(255,70,70,0.07);  border: 1px solid rgba(255,70,70,0.2); }
.status-icon { font-size: 1rem; margin-top: 0.05rem; flex-shrink: 0; }
.status-text { font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; line-height: 1.6; color: #8a9ab0; }

/* ══════════════════════════════════════════
   TABS
══════════════════════════════════════════ */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.25rem;
    background: transparent !important;
    border-bottom: 1px solid rgba(255,255,255,0.05);
    padding-bottom: 0;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.75rem !important;
    letter-spacing: 1.5px !important;
    text-transform: uppercase !important;
    color: #3a5060 !important;
    background: transparent !important;
    border: none !important;
    padding: 0.6rem 1.2rem !important;
    border-radius: 8px 8px 0 0 !important;
    transition: color 0.15s !important;
}
.stTabs [data-baseweb="tab"]:hover { color: #7a9ab0 !important; }
.stTabs [aria-selected="true"] {
    color: #00e6a0 !important;
    border-bottom: 2px solid #00e6a0 !important;
    background: rgba(0,230,160,0.04) !important;
}

/* ══════════════════════════════════════════
   PROGRESS / TOGGLE
══════════════════════════════════════════ */
.stProgress > div > div > div {
    background: linear-gradient(90deg, #00e6a0 0%, #5082ff 100%) !important;
    border-radius: 100px !important;
}
.stProgress > div > div {
    background: rgba(255,255,255,0.04) !important;
    border-radius: 100px !important;
}

/* ══════════════════════════════════════════
   DATAFRAME
══════════════════════════════════════════ */
[data-testid="stDataFrame"] > div {
    border: 1px solid rgba(255,255,255,0.06) !important;
    border-radius: 14px !important;
    overflow: hidden;
}

/* ══════════════════════════════════════════
   ALERTS / INFO
══════════════════════════════════════════ */
.stAlert {
    border-radius: 12px !important;
    font-family: 'Outfit', sans-serif !important;
}

/* ══════════════════════════════════════════
   FOOTER
══════════════════════════════════════════ */
.fin-footer {
    text-align: center;
    padding: 2rem 0 1rem;
    border-top: 1px solid rgba(255,255,255,0.04);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    color: #1e2e3a;
    letter-spacing: 2px;
    text-transform: uppercase;
}

/* ══════════════════════════════════════════
   EMPTY STATE
══════════════════════════════════════════ */
.empty-state {
    text-align: center;
    padding: 5rem 2rem;
}
.empty-state-icon { font-size: 2.8rem; margin-bottom: 1rem; opacity: 0.4; }
.empty-state-title {
    font-family: 'Outfit', sans-serif;
    font-size: 1.3rem;
    font-weight: 700;
    color: #2a3a4a;
    margin-bottom: 0.5rem;
}
.empty-state-desc { font-size: 0.9rem; color: #1e2e3a; }

hr { border: none !important; border-top: 1px solid rgba(255,255,255,0.05) !important; margin: 2rem 0 !important; }

/* ══════════════════════════════════════════
   EXAMPLE BUTTONS (sidebar)
══════════════════════════════════════════ */
.ex-btn-wrap .stButton > button {
    background: rgba(255,255,255,0.03) !important;
    color: #4a6070 !important;
    border: 1px solid rgba(255,255,255,0.06) !important;
    font-size: 0.8rem !important;
    padding: 0.5rem 0.8rem !important;
    text-align: left !important;
    font-family: 'Outfit', sans-serif !important;
    font-weight: 500 !important;
    letter-spacing: 0 !important;
    transition: all 0.15s !important;
}
.ex-btn-wrap .stButton > button:hover {
    background: rgba(0,230,160,0.06) !important;
    color: #00e6a0 !important;
    border-color: rgba(0,230,160,0.2) !important;
    transform: none !important;
    box-shadow: none !important;
}

/* dashboard info box */
.info-box {
    background: rgba(255,180,0,0.07);
    border: 1px solid rgba(255,180,0,0.25);
    border-radius: 12px;
    padding: 1rem 1.3rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: #ffb400;
    margin-top: 1.2rem;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
LABELS       = {0: "Positive", 1: "Neutral", 2: "Negative"}
LABEL_COLORS = {"Positive": "#00e6a0", "Neutral": "#5082ff", "Negative": "#ff4646"}
LABEL_EMOJI  = {"Positive": "📈", "Neutral": "📊", "Negative": "📉"}

# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []

# ─────────────────────────────────────────────
# MODEL LOADER (FIXED ✅)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_my_model():
    tokenizer = AutoTokenizer.from_pretrained(".")
    model = AutoModelForSequenceClassification.from_pretrained(".")
    model.eval()
    return tokenizer, model

# ─────────────────────────────────────────────
# TEXT GENERATOR (OPTIONAL)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_generator():
    return pipeline("text-generation", model="gpt2")

# ─────────────────────────────────────────────
# CHECK MODEL FILE EXISTS (FIXED ✅)
# ─────────────────────────────────────────────
weights_exist = os.path.exists("model.safetensors")

# ─────────────────────────────────────────────
# NOTEBOOK FUNCTIONS (unchanged logic)
# ─────────────────────────────────────────────
def predict(text, tokenizer, model):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
    probs = F.softmax(outputs.logits, dim=1)
    confidence, pred = torch.max(probs, dim=1)
    all_probs = probs.squeeze().numpy()
    return LABELS[pred.item()], confidence.item(), all_probs

def generate_explanation(text, label, confidence, generator):
    prompt = f"""
    Financial Text: {text}
    Sentiment: {label}
    Confidence: {confidence:.2f}

    Explain the financial reasoning clearly:
    """
    result = generator(prompt, max_length=120, do_sample=True,
                       temperature=0.7, pad_token_id=50256)
    full = result[0]["generated_text"]
    explanation = full[len(prompt):].strip()
    return explanation if explanation else full.strip()

def safety_check(conf):
    if conf < 0.6:
        return "warn", "Low confidence · Human review required"
    return "ok", "Reliable prediction"

def hallucination_check(text, explanation=""):
    keywords = ["loss", "profit", "revenue", "growth",
                "decline", "surge", "earnings", "market",
                "stock", "debt", "merger", "acquisition"]
    matches = [word for word in keywords if word in text.lower()]
    if len(matches) == 0:
        return "warn", "Possible hallucination · no financial keywords"
    return "ok", f"Grounded · {', '.join(matches[:3])}"

# ─────────────────────────────────────────────
# CHART HELPERS
# ─────────────────────────────────────────────
BG = "#0a1220"

def _ax_style(ax, fig):
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors="#3a5060", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

def make_confidence_chart(probs):
    fig, ax = plt.subplots(figsize=(7, 3))
    _ax_style(ax, fig)
    colors  = [LABEL_COLORS[l] for l in ["Positive", "Neutral", "Negative"]]
    labels  = ["Positive", "Neutral", "Negative"]
    bars    = ax.bar(range(3), probs, color=colors, width=0.45,
                     edgecolor="none", zorder=3,
                     linewidth=0, alpha=0.9)
    # value labels
    for i, (b, v) in enumerate(zip(bars, probs)):
        ax.text(i, v + 0.025, f"{v:.1%}",
                ha="center", va="bottom",
                color="#d0e4f0", fontsize=10,
                fontfamily="monospace", fontweight="600")
        # subtle base fill
        ax.bar(i, 1, color=colors[i], width=0.45, alpha=0.04, zorder=1)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels, color="#3a5060", fontsize=10, fontfamily="monospace")
    ax.set_ylim(0, 1.22)
    ax.yaxis.set_visible(False)
    ax.grid(False)
    plt.tight_layout(pad=0.4)
    return fig

def make_history_trend(history):
    if len(history) < 2:
        return None
    recent  = history[-10:]
    smap    = {"Positive": 1, "Neutral": 0, "Negative": -1}
    cmap    = {"Positive": "#00e6a0", "Neutral": "#5082ff", "Negative": "#ff4646"}
    vals    = [smap[h["label"]] for h in recent]
    cols    = [cmap[h["label"]] for h in recent]
    idx     = list(range(len(recent)))

    fig, ax = plt.subplots(figsize=(7, 2.8))
    _ax_style(ax, fig)
    ax.fill_between(idx, vals, 0, alpha=0.08, color="#00e6a0")
    ax.plot(idx, vals, color="#00e6a0", linewidth=2, zorder=3, alpha=0.6)
    ax.scatter(idx, vals, c=cols, s=55, zorder=4, edgecolors="none")
    ax.set_yticks([-1, 0, 1])
    ax.set_yticklabels(["Neg", "Neu", "Pos"], color="#3a5060", fontsize=8, fontfamily="monospace")
    ax.set_xticks(idx)
    ax.set_xticklabels([f"#{i+1}" for i in idx], color="#2a3a4a", fontsize=7.5, fontfamily="monospace")
    ax.axhline(0, color=(1,1,1,0.06), linewidth=0.8)
    ax.tick_params(bottom=False, left=False)
    plt.tight_layout(pad=0.4)
    return fig

def make_pie_chart(history):
    counts = [
        sum(1 for h in history if h["label"] == "Positive"),
        sum(1 for h in history if h["label"] == "Neutral"),
        sum(1 for h in history if h["label"] == "Negative"),
    ]
    fig, ax = plt.subplots(figsize=(4, 3.5))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    wedges, texts, autotexts = ax.pie(
        counts,
        labels=["Positive", "Neutral", "Negative"],
        colors=[LABEL_COLORS[l] for l in ["Positive", "Neutral", "Negative"]],
        autopct="%1.0f%%",
        explode=[0.02]*3,
        startangle=140,
        wedgeprops={"edgecolor": BG, "linewidth": 2},
    )
    for t in texts:
        t.set_color("#3a5060"); t.set_fontsize(9); t.set_fontfamily("monospace")
    for at in autotexts:
        at.set_color("#050c14"); at.set_fontsize(8.5); at.set_fontweight("bold")
    plt.tight_layout(pad=0.3)
    return fig

# ─────────────────────────────────────────────
# CHECK WEIGHTS
# ─────────────────────────────────────────────
weights_exist = os.path.exists("model.safetensors")

# ══════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo">
        <div class="sidebar-logo-name">Fin<span class="acc">Sentinel</span></div>
        <div class="sidebar-logo-sub">FinBERT · 3-class sentiment</div>
    </div>
    """, unsafe_allow_html=True)

    if weights_exist:
        st.markdown("""
        <div class="status-banner status-ok">
            <div class="status-icon">✅</div>
            <div class="status-text">finbert_model.pth found<br>Your trained weights are ready.</div>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="status-banner status-err">
            <div class="status-icon">❌</div>
            <div class="status-text">finbert_model.pth not found<br>
            Run Cell 4 in your notebook, then copy the .pth file here.</div>
        </div>""", unsafe_allow_html=True)

    st.markdown('<div class="sec-label">Options</div>', unsafe_allow_html=True)
    use_gpt2 = st.toggle("Enable GPT-2 Explanation", value=False,
                          help="generate_explanation() using GPT-2 (slow on CPU)")

    st.markdown('<div class="sec-label" style="margin-top:1.4rem;">Quick Examples</div>', unsafe_allow_html=True)
    examples = {
        "💹 Record Profits":   "The company reported record-breaking quarterly profits with 35% revenue growth year-over-year.",
        "⚖️ Rates Unchanged":  "The central bank kept interest rates unchanged, maintaining the current monetary policy stance.",
        "📉 Massive Layoffs":  "The firm announced massive layoffs and posted its worst quarterly loss in a decade.",
        "🏦 Merger Deal":      "Both companies confirmed a $4.2 billion merger deal pending regulatory approval.",
        "📊 Mixed Signals":    "Revenues increased slightly, but operating margins contracted due to rising input costs.",
    }
    with st.container():
        st.markdown('<div class="ex-btn-wrap">', unsafe_allow_html=True)
        for lbl, ex in examples.items():
            if st.button(lbl, key=f"ex_{lbl}", use_container_width=True):
                st.session_state["prefill"] = ex
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="sec-label" style="margin-top:1.4rem;">Recent History</div>', unsafe_allow_html=True)
    if st.session_state.history:
        for h in reversed(st.session_state.history[-5:]):
            color = LABEL_COLORS[h["label"]]
            st.markdown(f"""
            <div class="hist-item">
                <div class="hist-tag" style="color:{color};">{LABEL_EMOJI[h['label']]} {h['label']} · {h['confidence']:.0%}</div>
                <div class="hist-text">{h['text'][:58]}…</div>
            </div>""", unsafe_allow_html=True)
        if st.button("🗑 Clear History", use_container_width=True):
            st.session_state.history = []
            st.rerun()
    else:
        st.markdown('<div style="color:#1e2e3a;font-size:0.85rem;font-style:italic;padding:0.5rem 0;">No analyses yet.</div>',
                    unsafe_allow_html=True)

# ══════════════════════════════════════════════
# HERO
# ══════════════════════════════════════════════
st.markdown("""
<div class="hero-wrap">
    <div class="hero-eyebrow">FinBERT · PhraseBank + Twitter + FiQA</div>
    <div class="hero-title">Fin<span class="accent">Sentinel</span></div>
    <div class="hero-desc">Financial sentiment intelligence — powered by your fine-tuned FinBERT model</div>
</div>
""", unsafe_allow_html=True)

# ─── KPI METRICS ───
hist      = st.session_state.history
total     = len(hist)
pos_cnt   = sum(1 for h in hist if h["label"] == "Positive")
neg_cnt   = sum(1 for h in hist if h["label"] == "Negative")
avg_conf  = np.mean([h["confidence"] for h in hist]) if hist else 0

c1, c2, c3, c4 = st.columns(4)
for col, val, lbl, color in [
    (c1, total,              "Total Analyses", "#f0f6ff"),
    (c2, pos_cnt,            "Positive",       "#00e6a0"),
    (c3, neg_cnt,            "Negative",       "#ff4646"),
    (c4, f"{avg_conf:.0%}", "Avg Confidence",  "#5082ff"),
]:
    with col:
        st.markdown(f"""
        <div class="kpi-card" style="--kpi-color:{color};">
            <div class="kpi-num">{val}</div>
            <div class="kpi-lbl">{lbl}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ══════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════
tab_single, tab_batch, tab_dashboard = st.tabs([
    "🔍  Analyze", "📋  Batch Mode", "📊  Dashboard"
])

# ══════════════════════════════════════════════
# TAB 1 — SINGLE ANALYZE
# ══════════════════════════════════════════════
with tab_single:
    if not weights_exist:
        st.error(
            "**`finbert_model.pth` not found.**\n\n"
            "1. Run **Cell 4** in your notebook to train & save the model.\n"
            "2. Copy `finbert_model.pth` next to `app.py`.\n"
            "3. Restart Streamlit."
        )
    else:
        st.markdown('<div class="input-label">Financial Text</div>', unsafe_allow_html=True)
        default_val = st.session_state.get("prefill", "")
        user_text = st.text_area(
            label="", value=default_val, height=130,
            placeholder="Paste financial news, earnings excerpt, market commentary…",
            label_visibility="collapsed"
        )

        col_btn, col_clr = st.columns([5, 1])
        with col_btn:
            run_btn = st.button("⚡  Analyze with FinBERT", type="primary", use_container_width=True)
        with col_clr:
            if st.button("✕ Clear", use_container_width=True):
                st.session_state["prefill"] = ""
                st.rerun()

        if run_btn and user_text.strip():
            with st.spinner("Loading your trained FinBERT weights…"):
                tokenizer, model = load_my_model()
            with st.spinner("Running inference…"):
                label, confidence, all_probs = predict(user_text, tokenizer, model)
                s_status, s_msg = safety_check(confidence)
                h_status, h_msg = hallucination_check(user_text)

            st.session_state.history.append({
                "text": user_text, "label": label,
                "confidence": confidence, "probs": all_probs.tolist()
            })

            # ── RESULT BOX ──
            css_cls   = f"result-{label.lower()}"
            label_cls = f"label-{label.lower()}"
            emoji     = LABEL_EMOJI[label]

            st.markdown(f"""
            <div class="result-wrap {css_cls}">
                <div class="result-inner">
                    <div class="result-emoji">{emoji}</div>
                    <div class="result-text-block">
                        <div class="result-label {label_cls}">{label}</div>
                        <div class="result-conf-line">
                            <span class="conf-pill">Confidence {confidence:.1%}</span>
                            <span style="color:#2a3a4a;">Raw score {confidence:.4f}</span>
                        </div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # ── BADGES ──
            s_cls = "pill-ok" if s_status == "ok" else "pill-warn"
            h_cls = "pill-ok" if h_status == "ok" else "pill-warn"
            s_ic  = "✓" if s_status == "ok" else "⚠"
            h_ic  = "✓" if h_status == "ok" else "⚠"
            st.markdown(
                f'<div style="margin:0.8rem 0 1.2rem;">'
                f'<span class="pill {s_cls}">{s_ic} Safety · {s_msg}</span>'
                f'<span class="pill {h_cls}">{h_ic} Grounding · {h_msg}</span>'
                f'</div>',
                unsafe_allow_html=True
            )

            # ── PROBABILITY BREAKDOWN ──
            left_col, right_col = st.columns([1, 1])
            with left_col:
                st.markdown('<div class="sec-label">Probability Breakdown</div>', unsafe_allow_html=True)
                prob_rows = [
                    ("POS", all_probs[0], LABEL_COLORS["Positive"]),
                    ("NEU", all_probs[1], LABEL_COLORS["Neutral"]),
                    ("NEG", all_probs[2], LABEL_COLORS["Negative"]),
                ]
                for lbl_short, prob, color in prob_rows:
                    st.markdown(f"""
                    <div class="prob-row">
                        <span class="prob-label" style="color:{color};">{lbl_short}</span>
                        <div class="prob-bar-bg">
                            <div class="prob-bar-fill" style="width:{prob*100:.1f}%;background:{color};opacity:0.8;"></div>
                        </div>
                        <span class="prob-pct">{prob:.1%}</span>
                    </div>""", unsafe_allow_html=True)

            with right_col:
                st.markdown('<div class="sec-label">Confidence Chart</div>', unsafe_allow_html=True)
                fig = make_confidence_chart(all_probs)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

            # ── GPT-2 EXPLANATION ──
            if use_gpt2:
                st.markdown('<div class="sec-label" style="margin-top:1.2rem;">GPT-2 Explanation</div>',
                            unsafe_allow_html=True)
                with st.spinner("Generating explanation…"):
                    gen = load_generator()
                    explanation = generate_explanation(user_text, label, confidence, gen)
                st.markdown(f'<div class="explain-box">{explanation}</div>', unsafe_allow_html=True)

        elif run_btn:
            st.warning("Please enter some financial text to analyze.")

# ══════════════════════════════════════════════
# TAB 2 — BATCH MODE
# ══════════════════════════════════════════════
with tab_batch:
    if not weights_exist:
        st.error("**`finbert_model.pth` not found.** Train your model first (Cell 4).")
    else:
        st.markdown('<div class="input-label">Batch Input · one sentence per line</div>', unsafe_allow_html=True)
        batch_text = st.text_area(
            label="", height=180,
            placeholder="The company reported record profits.\nMarkets remained flat today.\nThe firm filed for bankruptcy protection.",
            label_visibility="collapsed"
        )

        if st.button("⚡  Analyze All Lines", use_container_width=True, key="batch_btn"):
            lines = [l.strip() for l in batch_text.strip().splitlines() if l.strip()]
            if not lines:
                st.warning("Please enter at least one line.")
            else:
                with st.spinner("Loading your trained model…"):
                    tokenizer, model = load_my_model()

                results = []
                prog = st.progress(0)
                for i, line in enumerate(lines):
                    lbl, conf, probs = predict(line, tokenizer, model)
                    s_s, s_m = safety_check(conf)
                    h_s, h_m = hallucination_check(line)
                    results.append({
                        "Text":       line,
                        "Sentiment":  f"{LABEL_EMOJI[lbl]} {lbl}",
                        "Confidence": f"{conf:.1%}",
                        "P(Pos)":     f"{probs[0]:.1%}",
                        "P(Neu)":     f"{probs[1]:.1%}",
                        "P(Neg)":     f"{probs[2]:.1%}",
                        "Safety":     s_m,
                        "Grounding":  h_m,
                    })
                    st.session_state.history.append({
                        "text": line, "label": lbl,
                        "confidence": conf, "probs": probs.tolist()
                    })
                    prog.progress((i + 1) / len(lines))

                st.markdown(f'<div class="sec-label" style="margin-top:1.2rem;">{len(results)} texts analyzed</div>',
                            unsafe_allow_html=True)
                st.dataframe(results, use_container_width=True, hide_index=True)

                # Distribution summary
                st.markdown('<div class="sec-label" style="margin-top:1.5rem;">Sentiment Distribution</div>',
                            unsafe_allow_html=True)
                counts = {"Positive": 0, "Neutral": 0, "Negative": 0}
                for r in results:
                    k = r["Sentiment"].split(" ")[1]
                    counts[k] += 1
                total_b = len(results)
                c1, c2, c3 = st.columns(3)
                for col, (lbl_name, cnt) in zip([c1, c2, c3], counts.items()):
                    color = LABEL_COLORS[lbl_name]
                    with col:
                        st.markdown(f"""
                        <div class="kpi-card" style="--kpi-color:{color};">
                            <div class="kpi-num">{cnt}</div>
                            <div class="kpi-lbl">{lbl_name} · {cnt/total_b:.0%}</div>
                        </div>""", unsafe_allow_html=True)

                # Batch confidence chart
                st.markdown('<div class="sec-label" style="margin-top:1.5rem;">Confidence by Prediction</div>',
                            unsafe_allow_html=True)
                conf_vals   = [float(r["Confidence"].strip("%")) / 100 for r in results]
                pred_labels = [r["Sentiment"].split(" ")[1] for r in results]
                bar_colors  = [LABEL_COLORS[p] for p in pred_labels]

                fig_b, ax_b = plt.subplots(figsize=(max(6, len(results) * 0.9), 3.2))
                _ax_style(ax_b, fig_b)
                ax_b.bar(range(len(results)), conf_vals, color=bar_colors,
                         width=0.5, edgecolor="none", alpha=0.85)
                for i, v in enumerate(conf_vals):
                    ax_b.text(i, v + 0.025, f"{v:.2f}", ha="center",
                              color="#d0e4f0", fontsize=8.5, fontfamily="monospace")
                ax_b.set_xticks(range(len(results)))
                ax_b.set_xticklabels(pred_labels, color="#3a5060", fontsize=8.5,
                                     rotation=30, ha="right", fontfamily="monospace")
                ax_b.set_ylim(0, 1.22)
                ax_b.yaxis.set_visible(False)
                ax_b.grid(False)
                plt.tight_layout(pad=0.4)
                st.pyplot(fig_b, use_container_width=True)
                plt.close(fig_b)

# ══════════════════════════════════════════════
# TAB 3 — DASHBOARD
# ══════════════════════════════════════════════
with tab_dashboard:
    hist = st.session_state.history
    if not hist:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-state-icon">📊</div>
            <div class="empty-state-title">No data yet</div>
            <div class="empty-state-desc">Run some analyses in the other tabs to populate your dashboard.</div>
        </div>""", unsafe_allow_html=True)
    else:
        total    = len(hist)
        pos_p    = sum(1 for h in hist if h["label"] == "Positive") / total
        neu_p    = sum(1 for h in hist if h["label"] == "Neutral")  / total
        neg_p    = sum(1 for h in hist if h["label"] == "Negative") / total
        avg_c    = np.mean([h["confidence"] for h in hist])
        low_conf = sum(1 for h in hist if h["confidence"] < 0.6)

        c1, c2, c3, c4, c5 = st.columns(5)
        for col, val, lbl, color in [
            (c1, total,          "Total",     "#f0f6ff"),
            (c2, f"{pos_p:.0%}", "Positive",  "#00e6a0"),
            (c3, f"{neu_p:.0%}", "Neutral",   "#5082ff"),
            (c4, f"{neg_p:.0%}", "Negative",  "#ff4646"),
            (c5, f"{avg_c:.0%}", "Avg Conf",  "#00e6a0"),
        ]:
            with col:
                st.markdown(f"""
                <div class="kpi-card" style="--kpi-color:{color};">
                    <div class="kpi-num">{val}</div>
                    <div class="kpi-lbl">{lbl}</div>
                </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        col_l, col_r = st.columns([3, 2])

        with col_l:
            st.markdown('<div class="sec-label">Sentiment Trend (Last 10)</div>', unsafe_allow_html=True)
            fig_t = make_history_trend(hist)
            if fig_t:
                st.pyplot(fig_t, use_container_width=True)
                plt.close(fig_t)
            else:
                st.info("Need at least 2 analyses for the trend chart.")

        with col_r:
            st.markdown('<div class="sec-label">Label Distribution</div>', unsafe_allow_html=True)
            fig_p = make_pie_chart(hist)
            st.pyplot(fig_p, use_container_width=True)
            plt.close(fig_p)

        if low_conf:
            st.markdown(f"""
            <div class="info-box">
                ⚠ {low_conf} prediction(s) had confidence &lt; 60% — human review recommended
            </div>""", unsafe_allow_html=True)

        st.markdown('<div class="sec-label" style="margin-top:1.8rem;">Full Prediction History</div>',
                    unsafe_allow_html=True)
        table = []
        for h in reversed(hist):
            table.append({
                "Text":       h["text"][:80] + ("…" if len(h["text"]) > 80 else ""),
                "Sentiment":  f"{LABEL_EMOJI[h['label']]} {h['label']}",
                "Confidence": f"{h['confidence']:.1%}",
                "P(Pos)":     f"{h['probs'][0]:.1%}",
                "P(Neu)":     f"{h['probs'][1]:.1%}",
                "P(Neg)":     f"{h['probs'][2]:.1%}",
                "Safety":     "✅ OK" if h["confidence"] >= 0.6 else "⚠️ Review",
            })
        st.dataframe(table, use_container_width=True, hide_index=True)

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("""
<div class="fin-footer">
    FinSentinel &nbsp;·&nbsp; FinBERT &nbsp;·&nbsp; PhraseBank + Twitter + FiQA &nbsp;·&nbsp; 3-class sentiment
</div>
""", unsafe_allow_html=True)
