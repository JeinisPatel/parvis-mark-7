"""
PARVIS — Streamlit Application v Xavier 7
Jeinis Patel, PhD Candidate and Barrister | University of London | Ethical AI Initiative
"""

import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import base64, os
from datetime import datetime
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from model import build_model, get_inference_engine, query_do_risk, NODE_META, EDGES_VE as EDGES
from quantum_diagnostics import diagnose, format_report
from bloch_sphere import draw_bloch_sphere, draw_comparison_chart

st.set_page_config(page_title="P.A.R.V.I.S — Bayesian Sentencing Network", layout="wide", initial_sidebar_state="collapsed",
    menu_items={"About":"PARVIS Xavier 7 — Research use only"})

@st.cache_data
def get_logo_b64():
    for p in ["ethical_ai_logo.png","parvis/ethical_ai_logo.png"]:
        if os.path.exists(p):
            with open(p,"rb") as f: return base64.b64encode(f.read()).decode()
    return None

logo_b64 = get_logo_b64()
# Watermark: injected fixed div. mix-blend-mode:multiply dissolves the black PNG background.
wm = f"""
<style>
#parvis-watermark {{
  position: fixed;
  bottom: 28px;
  right: 28px;
  width: 110px;
  height: 110px;
  background-image: url('data:image/png;base64,{logo_b64}');
  background-size: contain;
  background-repeat: no-repeat;
  background-position: center;
  opacity: 0.13;
  pointer-events: none;
  z-index: 9999;
  mix-blend-mode: multiply;
}}
</style>
<div id="parvis-watermark"></div>
""" if logo_b64 else ""

st.markdown(wm + """
<style>
/* ════════════════════════════════════════════════════════════════════════════
   PARVIS — Doctrinal Modernist design system
   Fraunces (display serif) · DM Sans (body) · JetBrains Mono (figures)
   Bone background · Deep navy ink · Oxblood accent
   ════════════════════════════════════════════════════════════════════════════ */

@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,400;0,9..144,500;0,9..144,600;0,9..144,700;1,9..144,400&family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,700;1,9..40,400&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
  --bg:        #F5F2EC;   /* warm bone */
  --surface:   #FBFAF7;   /* card */
  --surface-2: #EFEAE0;   /* sunken / well */
  --ink:       #0E1626;   /* deep navy-black, primary */
  --ink-2:     #2A3447;   /* secondary text */
  --muted:     #6B6358;   /* tertiary, captions */
  --muted-2:   #9A9285;   /* faintest legible */
  --hairline:  #D9D4C9;   /* warm border */
  --hairline-2:#ECE7DD;   /* subtle separator */
  --accent:    #8B2E2A;   /* oxblood — decisive */
  --accent-2:  #B85C4E;   /* warmer oxblood */
}

/* ── Background & body ──────────────────────────────────────────────────── */
.stApp { background-color: var(--bg) !important; }
body, .stApp, .stMarkdown, .stText, .element-container,
p, label, select, input, textarea, button, span, div {
    font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    color: var(--ink);
}

/* Display headings — Fraunces */
h1, h2, h3, h4 {
    font-family: 'Fraunces', Georgia, serif !important;
    font-feature-settings: "ss01", "ss02";
    letter-spacing: -0.01em;
    color: var(--ink);
}
h1 { font-weight: 600 !important; font-variation-settings: "opsz" 96; }
h2 { font-weight: 600 !important; font-variation-settings: "opsz" 48; }
h3 { font-weight: 500 !important; font-variation-settings: "opsz" 36; letter-spacing: -0.005em; }
h4, h5 { font-weight: 500 !important; font-variation-settings: "opsz" 24; }

/* Captions: lighter, slightly italic feel via weight */
.stCaption, [data-testid="stCaption"] {
    color: var(--muted) !important;
    font-size: 0.78rem !important;
    line-height: 1.55 !important;
}

/* ── File uploader hygiene (preserved from prior) ──────────────────────── */
[data-testid="stFileUploaderDropzone"] button svg { display: none !important; }
[data-testid="stFileUploaderDropzone"] button,
[data-testid="stFileUploaderDropzone"] button p,
[data-testid="stFileUploaderDropzone"] button span {
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.82rem !important;
    white-space: nowrap !important;
    overflow: visible !important;
    letter-spacing: 0 !important;
}
[data-testid="stFileUploaderDropzone"] small { font-size: 0.75rem !important; }

/* ════════════════════════════════════════════════════════════════════════════
   HEADER CLASSES — used by stacked Option 3 header
   ════════════════════════════════════════════════════════════════════════════ */

.parvis-header {
    text-align: center;
    padding: 1.2rem 0 1.4rem 0;
    border-bottom: 1px solid var(--hairline);
    margin-bottom: 0.6rem;
    position: relative;
}
.parvis-logo-wrap {
    display: flex;
    justify-content: center;
    margin-bottom: 0.85rem;
}
.parvis-logo-wrap img {
    height: 5.5rem;
    width: 5.5rem;
    object-fit: contain;
    /* Black-PNG dissolve trick + slight desaturation for harmony */
    filter: invert(1) contrast(1.4) brightness(0.4);
    opacity: 0.92;
}
.parvis-wordmark {
    font-family: 'Fraunces', Georgia, serif;
    font-variation-settings: "opsz" 144;
    font-size: 2.6rem;
    font-weight: 500;
    letter-spacing: 0.42em;
    margin: 0;
    color: var(--ink);
    line-height: 1;
    /* Optical adjustment: serif at this letter-spacing reads better with no
       text-indent compensation than the prior inline-image hack */
    padding-left: 0.42em;  /* compensate for trailing letter-spacing */
}
.parvis-subtitle {
    font-family: 'Fraunces', Georgia, serif;
    font-variation-settings: "opsz" 14;
    font-style: italic;
    font-weight: 400;
    color: var(--muted);
    font-size: 0.92rem;
    margin-top: 0.5rem;
    letter-spacing: 0.005em;
}
.parvis-meta {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.74rem;
    color: var(--muted);
    margin-top: 0.55rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
.parvis-meta .sep {
    color: var(--hairline);
    margin: 0 0.65rem;
}
.parvis-meta .ld { color: var(--ink-2); font-weight: 500; }

/* ── Inline DO readout chip (top right, sits on header rule) ───────────── */
.parvis-readout {
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    padding: 0.4rem 0.9rem 0.4rem 1.1rem;
    border-left: 2px solid var(--hairline);
    margin: 0.3rem 0 0.3rem 0;
}
.parvis-readout .lbl {
    font-size: 0.62rem;
    text-transform: uppercase;
    letter-spacing: 0.18em;
    color: var(--muted);
    font-weight: 600;
}
.parvis-readout .val {
    font-family: 'JetBrains Mono', 'SF Mono', monospace;
    font-size: 1.95rem;
    font-weight: 500;
    line-height: 1.05;
    margin-top: 2px;
    font-feature-settings: "tnum";
}
.parvis-readout .band {
    font-family: 'Fraunces', Georgia, serif;
    font-variation-settings: "opsz" 14;
    font-style: italic;
    font-size: 0.82rem;
    margin-top: 1px;
}

/* ════════════════════════════════════════════════════════════════════════════
   TABS — refined small-caps treatment
   ════════════════════════════════════════════════════════════════════════════ */

.stTabs [data-baseweb="tab-list"] {
    gap: 0;
    border-bottom: 1px solid var(--hairline);
    background: transparent !important;
    padding-bottom: 0;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.74rem !important;
    font-weight: 500 !important;
    text-transform: uppercase;
    letter-spacing: 0.13em !important;
    padding: 0.85rem 1.1rem !important;
    color: var(--muted) !important;
    background: transparent !important;
    border-bottom: 2px solid transparent !important;
    transition: color 0.18s ease, border-color 0.18s ease;
}
.stTabs [data-baseweb="tab"]:hover {
    color: var(--ink) !important;
    background: transparent !important;
}
.stTabs [aria-selected="true"] {
    color: var(--ink) !important;
    font-weight: 600 !important;
    border-bottom: 2px solid var(--accent) !important;
}
.stTabs [data-baseweb="tab-highlight"] { display: none !important; }

/* ════════════════════════════════════════════════════════════════════════════
   SLIDERS — preserved per-node colour coding
   ════════════════════════════════════════════════════════════════════════════ */

div[data-testid="stSlider"] > div > div > div > div {
    height: 8px !important;
    border-radius: 4px !important;
    cursor: pointer;
    transition: all 0.15s ease;
}
div[data-testid="stSlider"] > div > div > div > div > div {
    height: 20px !important; width: 20px !important;
    border-radius: 50% !important;
    box-shadow: 0 1px 3px rgba(14,22,38,0.18), 0 0 0 1px rgba(14,22,38,0.06) !important;
    top: -6px !important; cursor: grab !important;
    border: 2px solid var(--surface) !important;
    transition: transform 0.1s ease, box-shadow 0.1s ease;
}
div[data-testid="stSlider"] > div > div > div > div > div:hover {
    transform: scale(1.15) !important;
    box-shadow: 0 3px 10px rgba(14,22,38,0.24) !important;
}
/* Per-node slider colours — preserved from doctrinal palette */
div[data-testid="stSlider"][aria-label="N2 — Violent history"] > div > div > div > div { background:#A32D2D !important; }
div[data-testid="stSlider"][aria-label="N3 — Psychopathy (PCL-R)"] > div > div > div > div { background:#A32D2D !important; }
div[data-testid="stSlider"][aria-label="N4 — Sexual offence"] > div > div > div > div { background:#A32D2D !important; }
div[data-testid="stSlider"][aria-label="N18 — Dynamic risk"] > div > div > div > div { background:#A32D2D !important; }
div[data-testid="stSlider"][aria-label="N5 — Invalid risk tools"] > div > div > div > div { background:#185FA5 !important; }
div[data-testid="stSlider"][aria-label="N6 — Ineffective counsel"] > div > div > div > div { background:#185FA5 !important; }
div[data-testid="stSlider"][aria-label="N7 — Bail-denial cascade"] > div > div > div > div { background:#185FA5 !important; }
div[data-testid="stSlider"][aria-label="N9 — FASD"] > div > div > div > div { background:#534AB7 !important; }
div[data-testid="stSlider"][aria-label="N10 — Intergenerational trauma"] > div > div > div > div { background:#3B6D11 !important; }
div[data-testid="stSlider"][aria-label="N11 — No cultural treatment"] > div > div > div > div { background:#185FA5 !important; }
div[data-testid="stSlider"][aria-label="N12 — Gladue misapplication"] > div > div > div > div { background:#185FA5 !important; }
div[data-testid="stSlider"][aria-label="N13 — Gaming risk"] > div > div > div > div { background:#0F6E56 !important; }
div[data-testid="stSlider"][aria-label="N14 — Over-policing"] > div > div > div > div { background:#185FA5 !important; }
div[data-testid="stSlider"][aria-label="N15 — Temporal distortion"] > div > div > div > div { background:#185FA5 !important; }
div[data-testid="stSlider"][aria-label="N19 — No rehabilitation"] > div > div > div > div { background:#185FA5 !important; }

/* ════════════════════════════════════════════════════════════════════════════
   LEGACY UTILITY CLASSES — preserved for inline HTML across tabs
   ════════════════════════════════════════════════════════════════════════════ */

/* .pt — primary title (legacy; new header uses .parvis-wordmark) */
.pt {
    font-family: 'Fraunces', Georgia, serif;
    font-variation-settings: "opsz" 144;
    font-size: 2.4rem;
    font-weight: 500;
    letter-spacing: 0.32em;
    margin: 0;
    color: var(--ink);
}
.ps {
    font-family: 'Fraunces', Georgia, serif;
    font-variation-settings: "opsz" 14;
    font-style: italic;
    font-size: 0.88rem;
    color: var(--muted);
    margin-top: 5px;
    line-height: 1.5;
}
/* .dc / .dp / .dl / .db — DO score card pieces (used by dobar()) */
.dc {
    border-radius: 10px;
    padding: 0.85rem 1.1rem;
    text-align: center;
    background: var(--surface);
}
.dp {
    font-family: 'JetBrains Mono', 'SF Mono', monospace;
    font-size: 2.2rem;
    font-weight: 500;
    line-height: 1;
    font-feature-settings: "tnum";
}
.dl {
    font-size: 0.62rem;
    text-transform: uppercase;
    letter-spacing: 0.18em;
    font-weight: 600;
    margin-bottom: 4px;
}
.db {
    font-family: 'Fraunces', Georgia, serif;
    font-variation-settings: "opsz" 14;
    font-style: italic;
    font-size: 0.86rem;
    font-weight: 500;
    margin-top: 3px;
}
/* .sh — section heading (uppercase tag) */
.sh {
    font-size: 0.62rem;
    font-weight: 700;
    color: var(--muted-2);
    text-transform: uppercase;
    letter-spacing: 0.18em;
    margin-bottom: 0.5rem;
}
/* .qh — quantum highlight pill */
.qh {
    padding: 0.5rem 0.75rem;
    border-radius: 4px;
    margin: 0.3rem 0;
    font-size: 0.85rem;
}
/* .at — audit-text monospace block */
.at {
    font-family: 'JetBrains Mono', 'SF Mono', monospace;
    font-size: 0.76rem;
    line-height: 1.75;
    background: var(--surface-2);
    border-radius: 6px;
    padding: 1.25rem 1.4rem;
    border: 1px solid var(--hairline);
    border-left: 3px solid var(--ink);
    white-space: pre-wrap;
    color: var(--ink);
}

footer { visibility: hidden; }
#MainMenu { visibility: hidden; }
header { visibility: hidden; }

/* ════════════════════════════════════════════════════════════════════════════
   FORM INPUTS — refined hairlines
   ════════════════════════════════════════════════════════════════════════════ */

[data-testid="stSelectbox"] > div > div,
[data-testid="stTextInput"] > div > div > input,
[data-testid="stTextArea"] > div > div > textarea,
[data-testid="stNumberInput"] > div > div > input {
    border-color: var(--hairline) !important;
    border-radius: 4px !important;
    background: var(--surface) !important;
    font-family: 'DM Sans', sans-serif !important;
}
[data-testid="stSelectbox"] > div > div:focus-within,
[data-testid="stTextInput"] > div > div > input:focus,
[data-testid="stTextArea"] > div > div > textarea:focus {
    border-color: var(--ink) !important;
    box-shadow: 0 0 0 1px var(--ink) !important;
}
[data-testid="stExpander"] {
    border: 1px solid var(--hairline) !important;
    border-radius: 6px !important;
    background: var(--surface) !important;
}
[data-testid="stExpander"] summary {
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500;
}

/* ── Metric cards — refined ──────────────────────────────────────────── */
[data-testid="stMetric"] {
    background: var(--surface) !important;
    border: 1px solid var(--hairline) !important;
    border-radius: 6px !important;
    padding: 0.8rem 1.1rem !important;
}
[data-testid="stMetricLabel"] {
    font-size: 0.66rem !important;
    text-transform: uppercase;
    letter-spacing: 0.14em !important;
    color: var(--muted) !important;
    font-weight: 600 !important;
}
[data-testid="stMetricValue"] {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 1.5rem !important;
    color: var(--ink) !important;
    font-feature-settings: "tnum";
}

/* ── Buttons — restrained, judicial ─────────────────────────────────── */
[data-testid="stButton"] > button,
[data-testid="stDownloadButton"] > button,
[data-testid="stFormSubmitButton"] > button {
    border-radius: 4px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.04em;
    border: 1px solid var(--ink) !important;
    background: var(--ink) !important;
    color: var(--bg) !important;
    padding: 0.55rem 1.1rem !important;
    transition: background 0.15s ease, transform 0.05s ease;
}
[data-testid="stButton"] > button:hover,
[data-testid="stDownloadButton"] > button:hover,
[data-testid="stFormSubmitButton"] > button:hover {
    background: var(--accent) !important;
    border-color: var(--accent) !important;
    color: #FBFAF7 !important;
}
[data-testid="stButton"] > button:active { transform: translateY(1px); }
/* Secondary button variant — less weight */
[data-testid="stButton"] > button[kind="secondary"] {
    background: transparent !important;
    color: var(--ink) !important;
}

/* ── Alerts — softer surfaces ───────────────────────────────────────── */
[data-testid="stAlert"] {
    border-radius: 6px !important;
    border-left-width: 3px !important;
    font-family: 'DM Sans', sans-serif !important;
}

/* ── Footer ─────────────────────────────────────────────────────────── */
.parvis-footer {
    text-align: center;
    padding: 1.6rem 0 0.6rem 0;
    font-family: 'Fraunces', Georgia, serif;
    font-variation-settings: "opsz" 14;
    font-style: italic;
    font-size: 0.74rem;
    color: var(--muted);
    letter-spacing: 0.04em;
    border-top: 1px solid var(--hairline);
    margin-top: 2.2rem;
}
.parvis-footer-emoji { font-style: normal; }

/* ── Section dividers — hairline with optional centre mark ─────────── */
hr {
    border: none !important;
    border-top: 1px solid var(--hairline) !important;
    margin: 1.4rem 0 !important;
}
</style>""", unsafe_allow_html=True)

TC = {"constraint":"#BA7517","risk":"#A32D2D","distortion":"#185FA5",
      "mitigation":"#3B6D11","dual":"#534AB7","special":"#0F6E56","output":"#993C1D"}
TL = {"constraint":"Evidentiary constraint","risk":"Risk factor","distortion":"Systemic distortion",
      "mitigation":"Mitigating factor","dual":"Dual factor","special":"Causal detector","output":"Structural output"}

def rb(p):
    if p<.20: return "Very low","#3B6D11","#EAF3DE"
    if p<.40: return "Low","#3B6D11","#EAF3DE"
    if p<.55: return "Moderate","#BA7517","#FAEEDA"
    if p<.70: return "Elevated","#BA7517","#FAEEDA"
    if p<.85: return "High","#A32D2D","#FCEBEB"
    return "Very high","#A32D2D","#FCEBEB"

def dobar(p, label="DO designation risk", show_cr=False):
    bl,bc,bg = rb(p)
    # Build criminal record contribution badge if requested
    cr_badge = ""
    if show_cr and "criminal_record" in st.session_state:
        rec = st.session_state.criminal_record
        if rec:
            cal_weights = [e["cal_weight"] for e in rec]
            mean_cal = float(np.mean(cal_weights))
            n_conv   = len(rec)
            esc_pat  = st.session_state.get("cr_doc_adj",{}).get("escalation",{}).get("pattern","")
            esc_icon = {"escalating":"⚠️","de-escalating":"✅","desistance":"✅","stable":"—"}.get(esc_pat,"")
            cr_col   = "#A32D2D" if mean_cal < 0.5 else "#BA7517" if mean_cal < 0.7 else "#3B6D11"
            cr_badge = (
                f"<div style='margin-top:6px;padding:4px 10px;"
                f"background:rgba(0,0,0,.04);border-radius:6px;font-size:.72rem'>"
                f"<span style='color:#888'>Criminal record:</span> "
                f"<span style='color:{cr_col};font-weight:600'>{n_conv} conviction(s) · "
                f"mean calibrated weight {mean_cal*100:.0f}%</span>"
                f"{f'  ·  <span style="color:#555">{esc_icon} {esc_pat.title()} pattern (Boutilier)</span>' if esc_pat else ''}"
                f"</div>"
            )
    return f"""<div style="background:{bg};border:1px solid {bc}44;border-radius:12px;
    padding:.8rem 1.2rem;margin-bottom:1rem;display:flex;align-items:center;gap:1.5rem">
    <div style="text-align:center;min-width:80px">
      <div style="font-size:.7rem;color:{bc};margin-bottom:2px">Node 20</div>
      <div style="font-size:2rem;font-weight:700;font-family:monospace;color:{bc}">{p*100:.1f}%</div>
      <div style="font-size:.8rem;font-weight:600;color:{bc}">{bl}</div>
    </div>
    <div style="flex:1">
      <div style="font-size:.82rem;font-weight:500;margin-bottom:6px">{label} — posterior probability</div>
      <div style="height:5px;background:rgba(0,0,0,.08);border-radius:3px">
        <div style="width:{p*100:.0f}%;height:100%;background:{bc};border-radius:3px"></div>
      </div>
      {cr_badge}</div></div>"""

# ── Session state ─────────────────────────────────────────────────────────────
def _init():
    defs = {"model":None,"engine":None,"profile_ev":{},"gladue_checked":set(),"criminal_record":[],"cr_doc_adj":{},"saved_scenarios":{},
            "sce_checked":set(),"sce_values":{},"manual_ev":{},"doc_adj":{},"posteriors":{},
            "qdiags":{},"conn":"moderate","enex":"relevant","scefw":"morris","doc_res":[],"qbism_plain":"","qbism_dm":{}}
    for k,v in defs.items():
        if k not in st.session_state: st.session_state[k]=v
_init()

@st.cache_resource(show_spinner="Building Bayesian network...")
def _load():
    m=build_model(); return m, get_inference_engine(m)

if st.session_state.model is None:
    st.session_state.model, st.session_state.engine = _load()

# ── Factor data ───────────────────────────────────────────────────────────────
GF=[
  {"id":"g_r1","l":"Residential school — direct","n":10,"w":.18,"col":1,"sec":"Intergenerational trauma"},
  {"id":"g_r2","l":"Residential school — familial","n":10,"w":.14,"col":1,"sec":"Intergenerational trauma"},
  {"id":"g_sc","l":"Sixties Scoop / child welfare removal","n":10,"w":.14,"col":1,"sec":"Intergenerational trauma"},
  {"id":"g_dp","l":"Community displacement / relocation","n":10,"w":.10,"col":1,"sec":"Intergenerational trauma"},
  {"id":"g_cu","l":"Loss of language and cultural identity","n":12,"w":.10,"col":1,"sec":"Cultural disconnection"},
  {"id":"g_sp","l":"Absence of spiritual/ceremonial access","n":11,"w":.08,"col":1,"sec":"Cultural disconnection"},
  {"id":"g_fv","l":"Family violence / domestic abuse","n":10,"w":.12,"col":1,"sec":"Childhood & family"},
  {"id":"g_fo","l":"Foster care / group home placement","n":10,"w":.10,"col":1,"sec":"Childhood & family"},
  {"id":"g_pv","l":"Chronic poverty","n":10,"w":.08,"col":2,"sec":"Socioeconomic"},
  {"id":"g_ho","l":"Unstable housing / homelessness","n":18,"w":.08,"col":2,"sec":"Socioeconomic"},
  {"id":"g_em","l":"Structural employment barriers","n":18,"w":.07,"col":2,"sec":"Socioeconomic"},
  {"id":"g_ed","l":"Disrupted or denied education","n":10,"w":.07,"col":2,"sec":"Socioeconomic"},
  {"id":"g_sb","l":"Substance use linked to trauma","n":18,"w":.09,"col":2,"sec":"Substance & mental health"},
  {"id":"g_mh","l":"Untreated mental health conditions","n":18,"w":.08,"col":2,"sec":"Substance & mental health"},
  {"id":"g_gr","l":"Chronic grief and loss","n":10,"w":.08,"col":2,"sec":"Substance & mental health"},
  {"id":"g_op","l":"Over-policed community of origin","n":14,"w":.14,"col":2,"sec":"Systemic justice"},
  {"id":"g_yj","l":"Young offender system involvement","n":14,"w":.09,"col":2,"sec":"Systemic justice"},
  {"id":"g_pr","l":"Prior sentencing without Gladue analysis","n":12,"w":.12,"col":2,"sec":"Systemic justice"},
]

SF=[
  {"id":"s_ra","l":"Anti-Black / racialized racism documented","n":12,"w":.16,"fw":"morris","sec":"Structural racism"},
  {"id":"s_nb","l":"Neighbourhood structural disadvantage","n":14,"w":.14,"fw":"morris","sec":"Structural racism"},
  {"id":"s_cv","l":"Community violence exposure","n":10,"w":.12,"fw":"morris","sec":"Structural racism"},
  {"id":"s_rp","l":"Documented racial profiling","n":14,"w":.15,"fw":"morris","sec":"Structural racism"},
  {"id":"s_ir","l":"IRCA filed and before the court","n":12,"w":.20,"fw":"morris","sec":"IRCA"},
  {"id":"s_ij","l":"IRCA filed but disregarded by court","n":12,"w":.18,"fw":"morris","sec":"IRCA"},
  {"id":"s_bi","l":"Anti-Black systemic incarceration patterns","n":14,"w":.13,"fw":"morris","sec":"Black offender"},
  {"id":"s_bb","l":"Anti-Black bail practices documented","n": 7,"w":.12,"fw":"morris","sec":"Black offender"},
  {"id":"s_be","l":"Racialized educational exclusion","n":10,"w":.10,"fw":"morris","sec":"Black offender"},
  {"id":"s_sc","l":"State care involvement (non-racialized)","n":10,"w":.14,"fw":"ellis","sec":"Ellis — deprivation"},
  {"id":"s_ep","l":"Chronic poverty / economic deprivation","n":18,"w":.10,"fw":"ellis","sec":"Ellis — deprivation"},
  {"id":"s_et","l":"Trauma history without racialized component","n":10,"w":.11,"fw":"ellis","sec":"Ellis — deprivation"},
  {"id":"s_eg","l":"Geographic marginalization","n":11,"w":.09,"fw":"ellis","sec":"Ellis — deprivation"},
  {"id":"s_ee","l":"Educational deprivation","n":10,"w":.08,"fw":"ellis","sec":"Ellis — deprivation"},
  {"id":"s_pa","l":"Parity principle misapplied","n":12,"w":.12,"fw":"both","sec":"Judicial errors"},
  {"id":"s_se","l":"Sequencing error — SCE applied downstream","n":12,"w":.14,"fw":"both","sec":"Judicial errors"},
  {"id":"s_bs","l":"Belief stasis — SCE acknowledged but inert","n":12,"w":.16,"fw":"both","sec":"Judicial errors"},
]

def cmult(): return {"none":0,"absent":0,"weak":.30,"moderate":.65,"strong":.90,"direct":1.0}.get(st.session_state.conn,.65)
def emult(): return {"none":0,"peripheral":.35,"relevant":.70,"central":1.0}.get(st.session_state.enex,.70)

def gdelta():
    d={}
    for f in GF:
        if f["id"] in st.session_state.gladue_checked: d[f["n"]]=d.get(f["n"],0)+f["w"]
    return d

def sdelta():
    d={}; fw=(st.session_state.scefw or "morris").lower(); m=cmult() if fw!="ellis" else emult()
    sce_vals = st.session_state.get("sce_values", {})
    for f in SF:
        slider_val = sce_vals.get(f["id"], 0.0)
        if slider_val > 0.01:
            show=fw=="both" or (fw=="morris" and f["fw"]!="ellis") or (fw=="ellis" and f["fw"]!="morris")
            if show: d[f["n"]]=d.get(f["n"],0)+f["w"]*m*slider_val
    return d

# ── Inference ─────────────────────────────────────────────────────────────────
def run_inf():
    from model import compute_do_risk

    # Architecture: VE gives structural network priors; profile_ev directly
    # sets each observed node's posterior; Gladue/SCE apply as continuous
    # corrections on top. This avoids the binary-collapse problem where
    # converting profile floats to 0/1 forces all risk node posteriors to
    # exactly 0.0, destroying all nuance in the Node 20 formula.

    # Step 1: Run VE with no evidence → network structural priors
    # Only pass very high-confidence manual evidence as hard binary
    hard_ev={}
    for nid,prob in st.session_state.manual_ev.items():
        if prob>=0.85 or prob<=0.15:  # Only very certain manual overrides
            hard_ev[str(nid)]=1 if prob>=0.5 else 0
    hard_ev.pop("20",None)
    post=query_do_risk(st.session_state.engine, hard_ev)

    # Step 2: Apply profile evidence as direct continuous posterior values
    # Profile_ev represents the case-specific probability for each node —
    # we assign these directly rather than forcing binary collapse
    for nid,prob in st.session_state.profile_ev.items():
        if str(nid) not in hard_ev:
            post[nid]=float(np.clip(prob,.05,.95))

    # Step 3: Apply Gladue, Morris/Ellis SCE, and document adjustments
    # These are additional continuous corrections ON TOP of the profile values.
    # Always applied — no 'not in bev' guard (that was the original bug).
    for nid,d in {**gdelta(),**sdelta(),**st.session_state.doc_adj}.items():
        post[nid]=float(np.clip(post.get(nid,0.5)+d,.05,.95))

    # Step 4: Compute Node 20 using full model formula
    # Includes: record reliability (N7/N6), Ewert tool validity (N5→N3/N4),
    # and age burnout multiplier (N15). All from model.compute_do_risk.
    post[20]=compute_do_risk(post)
    st.session_state.posteriors=post
    st.session_state.qdiags=diagnose(post,hard_ev,list(st.session_state.gladue_checked),
        list(st.session_state.sce_checked),st.session_state.profile_ev,st.session_state.conn)

def _sync_profile_from_widgets():
    """
    Read all Case Profile widget values from st.session_state (set by their key= params)
    and recompute profile_ev. Called BEFORE the header renders so the DO score
    is always current — not one step behind.
    """
    ss = st.session_state
    # Read widget values — use .get() with defaults matching widget defaults
    age    = ss.get("age", 35)
    idbg   = ss.get("id_bg", "Not recorded / unknown")
    pclr   = ss.get("pclr", 20)
    s99    = ss.get("s99", 3)
    viol   = ss.get("viol", "Serious")
    fasd   = ss.get("fasd", "None / not assessed")
    sub    = ss.get("sub", "Moderate")
    peers  = ss.get("peers", "Some — limited")
    stab   = ss.get("stab", "Marginal")
    det    = ss.get("det", 60)
    counsel= ss.get("counsel", "Marginal")
    gr     = ss.get("gr", "No report commissioned")
    tools  = ss.get("tools", "Standard, no cultural qualification")
    pol    = ss.get("pol", "Strong — documented over-surveillance")
    prov   = ss.get("prov", "Medium rate")
    prog   = ss.get("prog", "Limited availability")
    rehab  = ss.get("rehab", "Minimal")

    isr = idbg in ["Indigenous — s.718.2(e) + Gladue","Black — Morris IRCA","Other racialized — Morris"]
    pev={}
    pev[2] ={"None":.08,"Minor/historical":.25,"Moderate":.50,"Serious":.78,"Established pattern":.90}.get(viol,.50)
    pev[3] =.82 if pclr>=30 else .55 if pclr>=20 else .30 if pclr>=10 else .12
    pev[4] =.82 if s99>=6 else .55 if s99>=4 else .32 if s99>=2 else .12
    pev[5] ={"Culturally validated only":.10,"Mix — partially qualified":.45,
             "Standard, no cultural qualification":.85 if isr else .40,"No actuarial tools":.15}.get(tools,.40)
    pev[6] ={"Adequate":.15,"Marginal":.45,"Inadequate — no cultural investigation":.72,
             "Ineffective — constitutional breach":.90}.get(counsel,.45)
    pev[7] =.85 if det>180 else .70 if det>90 else .40 if det>30 else .15
    pev[9] ={"None / not assessed":.15,"Suspected, undiagnosed":.50,"Confirmed diagnosis":.88}.get(fasd,.15)
    pev[10]=min(.90,.45+(.20 if "Indigenous" in idbg else 0))
    pev[11]={"Yes — full culturally grounded":.10,"Limited availability":.55,
             "No culturally appropriate programming":.85}.get(prog,.55)
    pev[12]={"Yes — full report before court":.15,"Partial / summary only":.50,
             "No report commissioned":.82,"Report commissioned, disregarded":.92}.get(gr,.82)
    pev[13]=.75 if "gaming" in rehab.lower() else .22
    pev[14]={"No evidence":.15,"Some — marginal":.50,"Strong — documented over-surveillance":.85}.get(pol,.50)
    pev[15]=.85 if age>=55 else .70 if age>=45 else .40 if age>=35 else .20
    pev[16]={"Low DO designation rate":.20,"Medium rate":.45,"High DO designation rate":.72}.get(prov,.45)
    sv ={"None / in remission":.15,"Low":.35,"Moderate":.60,"High — dependency":.80}.get(sub,.60)
    pv ={"None identified":.10,"Some — limited":.35,"Strong — primary network":.65}.get(peers,.35)
    stv={"Stable":.10,"Marginal":.40,"Unstable / homeless":.70}.get(stab,.40)
    pev[18]=float(np.clip((sv+pv+stv)/3+.05,.05,.92))
    rv ={"Strong — consistent":.10,"Moderate":.35,"Minimal":.60,"None — apparent refusal":.80,
         "Anomalously positive (gaming risk)":.30}.get(rehab,.60)
    pev[19]=float(np.clip(rv+(.12 if prog=="No culturally appropriate programming" else 0),.05,.90))
    # Also sync Gladue and SCE checked sets from checkbox keys
    gl_checked = {f["id"] for f in GF if ss.get(f"gl_{f['id']}", False)}
    sce_checked = {f["id"] for f in SF if ss.get(f"sce_{f['id']}", False)}
    ss["gladue_checked"] = gl_checked
    ss["sce_checked"]    = sce_checked
    ss["profile_ev"]     = pev
    # Sync sce_values from slider keys (continuous values, 0.0-1.0)
    if "sce_values" not in ss:
        ss["sce_values"] = {}
    # Sync connection/framework settings
    if "conn_s" in ss:  ss["conn"] = ss["conn_s"]
    if "enex_s" in ss:  ss["enex"] = ss["enex_s"]
    if "scefw_r" in ss: ss["scefw"] = ss["scefw_r"].lower()  # radio returns capitalised


_sync_profile_from_widgets()
run_inf()
P=st.session_state.posteriors
dp=P[20]; bl,bc,bg=rb(dp)

# ── Header ────────────────────────────────────────────────────────────────────
# Stacked Option 3 layout: logo (5.5rem) above wordmark, both centred,
# with subtitle and meta line. DO readout chip aligns right of the wordmark
# block as a refined analytical chip (not a colour-saturated card).

logo_html = (
    f'<div class="parvis-logo-wrap"><img src="data:image/png;base64,{logo_b64}" alt="Ethical AI"/></div>'
    if logo_b64 else ''
)

ct, cd = st.columns([4, 1])
with ct:
    st.markdown(f"""
    <div class="parvis-header">
      {logo_html}
      <div class="parvis-wordmark">P.A.R.V.I.S</div>
      <div class="parvis-subtitle">Probabilistic and Analytical Reasoning Virtual Intelligence System</div>
      <div class="parvis-meta">
        <span class="ld">University of London</span>
        <span class="sep">·</span>
        <span class="ld">Ethical AI Initiative</span>
        <span class="sep">·</span>
        <span class="ld">Jeinis Patel, PhD Candidate &amp; Barrister</span>
        <span class="sep">·</span>
        © 2026
      </div>
    </div>
    """, unsafe_allow_html=True)
with cd:
    st.markdown(f"""
    <div class="parvis-readout" style="color:{bc}">
      <div class="lbl">Node 20 · DO Risk</div>
      <div class="val">{dp*100:.1f}<span style="font-size:1.1rem;opacity:.6">%</span></div>
      <div class="band">{bl}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>",unsafe_allow_html=True)

# ── Node positions ────────────────────────────────────────────────────────────
NP={1:(.50,.92),2:(.12,.73),3:(.50,.73),4:(.88,.73),
    5:(.07,.55),6:(.23,.55),9:(.40,.55),13:(.57,.55),15:(.73,.55),
    7:(.07,.38),10:(.23,.38),11:(.40,.38),14:(.57,.38),17:(.73,.38),
    8:(.07,.20),12:(.23,.20),16:(.40,.20),18:(.57,.20),19:(.73,.20),
    20:(.50,.03)}

def draw_dag(post,sel=None):
    fig,ax=plt.subplots(figsize=(13,9),facecolor='#fafafa')
    ax.set_xlim(-.02,1.02);ax.set_ylim(-.08,1.02);ax.axis('off');ax.set_facecolor('#fafafa')
    for y,h,lbl,lx in [(.83,.10,"Layer I — Substantive risk",.52),
                        (.29,.53,"Layer II — Systemic distortion & doctrinal fidelity",.52),
                        (-.04,.09,"Layer III — Structural output",.52)]:
        ax.add_patch(plt.Rectangle((0,y),1.0,h,color='#f0f0f0',alpha=.55,zorder=0))
        ax.text(lx,y+h-.015,lbl,fontsize=8,color='#bbb',fontweight='bold',va='top',ha='center',zorder=1)
    for f,t in EDGES:
        if f not in NP or t not in NP: continue
        x1,y1=NP[f];x2,y2=NP[t];hi=sel and (f==sel or t==sel)
        ax.annotate("",xy=(x2,y2),xytext=(x1,y1),
            arrowprops=dict(arrowstyle="-|>",color='#888' if hi else '#ccc',lw=1.2 if hi else .6,
            connectionstyle="arc3,rad=0.05"))
    NR={1:.055,20:.055}
    for nid,(x,y) in NP.items():
        m=NODE_META[nid];col=TC[m["type"]];p=post.get(nid,.5);iS=sel==nid
        r=NR.get(nid,.040)
        ax.add_patch(plt.Circle((x,y),r,color=col if iS else col+'28',ec=col,lw=2 if iS else 1,zorder=3))
        th=np.linspace(-np.pi/2,-np.pi/2+2*np.pi*p,60)
        ax.plot(x+(r+.010)*np.cos(th),y+(r+.010)*np.sin(th),color=col,lw=2.5,alpha=.85,zorder=4)
        ax.text(x,y,str(nid),ha='center',va='center',fontsize=8 if nid<10 else 7,
                fontweight='bold',color='white' if iS else col,zorder=5)
        lbl=m["short"][:14]+("…" if len(m["short"])>14 else "")
        ax.text(x,y-r-.025,lbl,ha='center',va='top',fontsize=6.5,color='#555',zorder=5)
        ax.text(x,y-r-.050,f'{p*100:.0f}%',ha='center',va='top',fontsize=6,color=col,fontweight='bold',zorder=5,alpha=.8)
    handles=[plt.Line2D([0],[0],marker='o',color='w',markerfacecolor=c,markeredgecolor=c,
             markersize=8,label=TL[t]) for t,c in TC.items()]
    ax.legend(handles=handles,loc='upper right',fontsize=7.5,framealpha=.92,edgecolor='#ddd')
    plt.tight_layout(pad=.5);return fig

# ── CanLII availability ───────────────────────────────────────────────────────
try:
    from canlii_client import (search_node_developments, get_tetrad_updates,
                                is_configured as canlii_ok)
    CANLII_ON = True
except ImportError:
    CANLII_ON = False
    def canlii_ok(): return False

# ── Tabs ──────────────────────────────────────────────────────────────────────
TABS=st.tabs(["Architecture","Profile","Intake",
              "Criminal Record","Gladue","SCE",
              "Risk & Distortions","Inference","Documents",
              "Scenarios","Quantum","Report"])

# ── T1: Architecture ──────────────────────────────────────────────────────────
with TABS[0]:
    cl,cr=st.columns([3,1])
    with cl:
        opts={None:"— none —"};opts.update({n:f"N{n}: {NODE_META[n]['name']}" for n in range(1,21)})
        sel=st.selectbox("Inspect node",list(opts.keys()),format_func=lambda x:opts[x])
        st.pyplot(draw_dag(P,sel),use_container_width=True)
    with cr:
        if sel:
            m=NODE_META[sel];col=TC[m["type"]];p=P.get(sel,.5)
            st.markdown(f"""<div style="background:{col}18;border:1px solid {col}55;border-radius:12px;padding:1rem">
            <div style="font-size:.68rem;color:{col};font-weight:700">{TL[m['type']]}</div>
            <div style="font-size:1rem;font-weight:700;margin-top:4px">N{sel}: {m['name']}</div>
            <div style="font-size:2rem;font-weight:700;font-family:monospace;color:{col};margin:8px 0">{p*100:.1f}%</div>
            <div style="height:5px;background:#eee;border-radius:3px">
              <div style="width:{p*100:.0f}%;height:100%;background:{col};border-radius:3px"></div>
            </div></div>""",unsafe_allow_html=True)
        else:
            st.markdown("<div class='sh'>Node types</div>",unsafe_allow_html=True)
            for t,c in TC.items(): st.markdown(f"<span style='color:{c}'>●</span>&nbsp;{TL[t]}",unsafe_allow_html=True)
            st.markdown("---")
            st.markdown(dobar(dp),unsafe_allow_html=True)

# ── T2: Case profile ──────────────────────────────────────────────────────────
with TABS[1]:
    st.markdown("### Case profile")
    st.caption("Each field maps to network nodes and drives Variable Elimination.")
    st.markdown(dobar(P[20]),unsafe_allow_html=True)
    c1,c2=st.columns(2);pev={}
    with c1:
        st.markdown("##### Offender characteristics")
        age=st.slider("Age at sentencing",18,80,35,key="age")
        st.caption(f"Node 15 — age {age}: {'strong burnout attenuation' if age>=55 else 'moderate' if age>=45 else 'minimal'}")
        identity=st.selectbox("Identity background",["Not recorded / unknown",
            "Indigenous — s.718.2(e) + Gladue applies","Black — Morris IRCA framework",
            "Other racialized — Morris framework","Non-racialized, socially disadvantaged — Ellis",
            "No identified systemic disadvantage"],key="id_bg")
        pclr=st.slider("PCL-R score",0,40,20,key="pclr")
        st.caption(f"N3: {'High ≥30 — Ewert/Larsen caveat APPLIES' if pclr>=30 else 'Moderate' if pclr>=20 else 'Low'}")
        s99=st.slider("Static-99R score",0,12,3,key="s99")
        st.caption(f"N4: {'High ≥6' if s99>=6 else 'Moderate' if s99>=4 else 'Low'} — Ewert validation caveat")
        violence=st.selectbox("Serious violence history",["None","Minor/historical","Moderate","Serious","Established pattern"],key="viol")
        fasd=st.selectbox("FASD diagnosis",["None / not assessed","Suspected, undiagnosed","Confirmed diagnosis"],key="fasd")
        st.markdown("##### Dynamic risk · Node 18")
        sub=st.selectbox("Substance use",["None / in remission","Low","Moderate","High — dependency"],key="sub")
        peers=st.selectbox("Antisocial peer associations",["None identified","Some — limited","Strong — primary network"],key="peers")
        stab=st.selectbox("Employment / housing stability",["Stable","Marginal","Unstable / homeless"],key="stab")
    with c2:
        st.markdown("##### Procedural integrity · Distortion nodes")
        det=st.slider("Pre-trial detention (days)",0,730,60,key="det")
        st.caption(f"N7: {'HIGH — coercive plea cascade risk' if det>90 else 'Moderate' if det>30 else 'Low'} ({det} days)")
        counsel=st.selectbox("Quality of defence counsel",["Adequate","Marginal",
            "Inadequate — no cultural investigation","Ineffective — constitutional breach"],key="counsel")
        gr=st.selectbox("Gladue / SCE report commissioned",["Yes — full report before court",
            "Partial / summary only","No report commissioned","Report commissioned, disregarded"],key="gr")
        tools=st.selectbox("Risk tools applied",["Culturally validated only","Mix — partially qualified",
            "Standard, no cultural qualification","No actuarial tools"],key="tools")
        pol=st.selectbox("Over-policing indicator",["No evidence","Some — marginal",
            "Strong — documented over-surveillance"],key="pol")
        prov=st.selectbox("Province of prosecution",["Low DO designation rate","Medium rate",
            "High DO designation rate"],key="prov")
        st.markdown("##### Rehabilitative context · Nodes 11, 19")
        prog=st.selectbox("Indigenous / cultural programming",["Yes — full culturally grounded",
            "Limited availability","No culturally appropriate programming"],key="prog")
        st.caption("Natomagan 2022 ABCA 48: absence is systemic failure, not offender characteristic")
        rehab=st.selectbox("Rehabilitation engagement",["Strong — consistent","Moderate","Minimal",
            "None — apparent refusal","Anomalously positive (gaming risk)"],key="rehab")

    ir=identity in ["Indigenous — s.718.2(e) + Gladue applies","Black — Morris IRCA framework","Other racialized — Morris framework"]
    pev[2]={"None":.08,"Minor/historical":.25,"Moderate":.50,"Serious":.78,"Established pattern":.90}[violence]
    pev[3]=.82 if pclr>=30 else .55 if pclr>=20 else .30 if pclr>=10 else .12
    pev[4]=.82 if s99>=6 else .55 if s99>=4 else .32 if s99>=2 else .12
    pev[5]={"Culturally validated only":.10,"Mix — partially qualified":.45,"Standard, no cultural qualification":.85 if ir else .40,"No actuarial tools":.15}[tools]
    pev[6]={"Adequate":.15,"Marginal":.45,"Inadequate — no cultural investigation":.72,"Ineffective — constitutional breach":.90}[counsel]
    pev[7]=.85 if det>180 else .70 if det>90 else .40 if det>30 else .15
    pev[9]={"None / not assessed":.15,"Suspected, undiagnosed":.50,"Confirmed diagnosis":.88}[fasd]
    pev[10]=min(.90,.45+(.20 if "Indigenous" in identity else 0))
    pev[11]={"Yes — full culturally grounded":.10,"Limited availability":.55,"No culturally appropriate programming":.85}[prog]
    pev[12]={"Yes — full report before court":.15,"Partial / summary only":.50,"No report commissioned":.82,"Report commissioned, disregarded":.92}[gr]
    pev[13]=.75 if rehab=="Anomalously positive (gaming risk)" else .22
    pev[14]={"No evidence":.15,"Some — marginal":.50,"Strong — documented over-surveillance":.85}[pol]
    pev[15]=.85 if age>=55 else .70 if age>=45 else .40 if age>=35 else .20
    pev[16]={"Low DO designation rate":.20,"Medium rate":.45,"High DO designation rate":.72}[prov]
    sv={"None / in remission":.15,"Low":.35,"Moderate":.60,"High — dependency":.80}[sub]
    pv={"None identified":.10,"Some — limited":.35,"Strong — primary network":.65}[peers]
    stv={"Stable":.10,"Marginal":.40,"Unstable / homeless":.70}[stab]
    pev[18]=float(np.clip((sv+pv+stv)/3+.05,.05,.92))
    rv={"Strong — consistent":.10,"Moderate":.35,"Minimal":.60,"None — apparent refusal":.80,"Anomalously positive (gaming risk)":.30}[rehab]
    pev[19]=float(np.clip(rv+(.12 if prog=="No culturally appropriate programming" else 0),.05,.90))
    st.session_state.profile_ev=pev
    run_inf();P=st.session_state.posteriors
    bl2,bc2,_=rb(P[20])
    st.success(f"Node 20 — DO designation risk: **{P[20]*100:.1f}%** · {bl2}")

# ── T3: Gladue ────────────────────────────────────────────────────────────────
with TABS[4]:
    st.markdown("### Gladue factors")
    st.caption("*R v Gladue* [1999] · *R v Ipeelee* [2012] · No causation requirement")
    st.markdown(dobar(P[20]),unsafe_allow_html=True)
    secs={}
    for f in GF: secs.setdefault(f["sec"],[]).append(f)
    cg=set()
    c1,c2=st.columns(2)
    for sec,facs in secs.items():
        t=c1 if facs[0]["col"]==1 else c2
        with t:
            st.markdown(f"<div class='sh'>{sec}</div>",unsafe_allow_html=True)
            for f in facs:
                if st.checkbox(f"{f['l']} · N{f['n']} (+{f['w']*100:.0f}%)",key=f"gl_{f['id']}",
                               value=f["id"] in st.session_state.gladue_checked): cg.add(f["id"])
    st.session_state.gladue_checked=cg
    run_inf();P=st.session_state.posteriors
    st.success(f"Node 20: **{P[20]*100:.1f}%** · {rb(P[20])[0]}")

# ── T4: Morris/Ellis SCE ──────────────────────────────────────────────────────
with TABS[5]:
    st.markdown("### Morris / Ellis SCE")
    st.caption("*R v Morris* 2021 ONCA 680 · *R v Ellis* 2022 BCCA 278")
    st.markdown(dobar(P[20]),unsafe_allow_html=True)
    c1,c2=st.columns([1,2])
    with c1:
        fw=st.radio("Framework",["Morris","Ellis","Both"],
                    index=["morris","ellis","both"].index((st.session_state.scefw or "morris").lower() if (st.session_state.scefw or "morris").lower() in ["morris","ellis","both"] else 0),key="scefw_r")
        st.session_state.scefw=fw.lower()
    with c2:
        if (st.session_state.scefw or "morris").lower()!="ellis":
            st.markdown("**Morris para 97 — connection gate**")
            conn=st.select_slider("Connection strength",["none","absent","weak","moderate","strong","direct"],
                                  value=st.session_state.conn,key="conn_s")
            st.session_state.conn=conn
            st.info(f"Weight multiplier: **{cmult():.0%}** — {'full belief revision obligation' if cmult()>=.9 else 'partial' if cmult()>=.6 else 'limited'}")
        if (st.session_state.scefw or "morris").lower()!="morris":
            nx_v=st.selectbox("Ellis deprivation nexus",["none","peripheral","relevant","central"],
                              index=["none","peripheral","relevant","central"].index(st.session_state.enex),key="enex_s")
            st.session_state.enex=nx_v
    st.markdown("---")
    # ── SCE factors as continuous sliders (0 = absent, 1 = fully established) ──
    ss={}
    for f in SF:
        fw2=(st.session_state.scefw or "morris").lower()
        show=fw2=="both" or (fw2=="morris" and f["fw"]!="ellis") or (fw2=="ellis" and f["fw"]!="morris")
        if show: ss.setdefault(f["sec"],[]).append(f)

    sce_vals = dict(st.session_state.get("sce_values", {}))
    st.markdown("<div style='font-size:12px;color:#888;margin-bottom:8px'>"
                "Slide each factor from <b>0</b> (absent) → <b>0.5</b> (partial) → <b>1.0</b> (fully established). "
                "Partial values encode degrees of evidentiary strength.</div>",
                unsafe_allow_html=True)

    cols3=st.columns(3)
    for i,(sec,facs) in enumerate(ss.items()):
        with cols3[i%3]:
            st.markdown(f"<div class='sh'>{sec}</div>",unsafe_allow_html=True)
            for f in facs:
                fw2=(st.session_state.scefw or "morris").lower()
                col_sce = "#185FA5" if fw2=="morris" or f["fw"]=="both" else "#534AB7"
                cur_val = sce_vals.get(f["id"], 0.0)
                v = st.slider(
                    f"{f['l']} · N{f['n']}",
                    0.0, 1.0, float(cur_val), 0.05,
                    key=f"sce_{f['id']}",
                    format="%.2f"
                )
                sce_vals[f["id"]] = v
                if v > 0.01:
                    pct = f"+{v*f['w']*cmult()*100:.1f}pp" if fw2!="ellis" else f"+{v*f['w']*emult()*100:.1f}pp"
                    st.markdown(
                        f"<div style='font-size:.68rem;color:{col_sce};"
                        f"margin-top:-12px;margin-bottom:4px'>"
                        f"{'●' * min(int(v*5)+1, 5)} {v*100:.0f}% established · {pct}</div>",
                        unsafe_allow_html=True
                    )

    st.session_state.sce_values = sce_vals
    # Keep sce_checked in sync for backwards compatibility with QBism diagnostics
    st.session_state.sce_checked = {fid for fid,v in sce_vals.items() if v > 0.01}
    run_inf();P=st.session_state.posteriors
    st.success(f"Node 20: **{P[20]*100:.1f}%** · {rb(P[20])[0]}")

# ── T5: Evidence review ───────────────────────────────────────────────────────
with TABS[6]:
    st.markdown("### Evidence review")
    st.caption("Fine-tune node probabilities. Values auto-set from Case Profile and Gladue/SCE tabs.")
    st.markdown(dobar(P[20]),unsafe_allow_html=True)
    ev_nodes=[n for n in NODE_META if NODE_META[n]["ev"]]
    rn=[n for n in ev_nodes if NODE_META[n]["type"]=="risk"]
    dn=[n for n in ev_nodes if NODE_META[n]["type"]!="risk"]
    man=dict(st.session_state.manual_ev)
    c1,c2=st.columns(2)
    def slgrp(nodes,cont,label):
        with cont:
            st.markdown(f"##### {label}")
            for nid in nodes:
                m=NODE_META[nid];col=TC[m["type"]];cur=P.get(nid,.5)
                v=st.slider(f"N{nid} — {m['short']}",0.0,1.0,float(cur),.01,key=f"ev_{nid}",format="%.2f",label_visibility="visible")
                st.markdown(f"<div style='font-size:.72rem;color:{col};margin-top:-12px;margin-bottom:6px'>P(High) = {v*100:.0f}%</div>",unsafe_allow_html=True)
                if abs(v-st.session_state.profile_ev.get(nid,.5))>.015: man[nid]=v
    slgrp(rn,c1,"Risk factor nodes"); slgrp(dn,c2,"Systemic distortion nodes")
    st.session_state.manual_ev=man
    if st.button("Reset all to priors",key="rst"):
        for k in ["profile_ev","manual_ev","doc_adj"]: st.session_state[k]={}
        st.session_state.gladue_checked=set();st.session_state.sce_checked=set()
        st.rerun()
    run_inf()

# ── T6: Inference ─────────────────────────────────────────────────────────────
with TABS[7]:
    P=st.session_state.posteriors;dp6=P[20];bl6,bc6,bg6=rb(dp6)
    st.markdown("### Inference — posterior distribution")
    st.caption("Variable Elimination posteriors (pgmpy). Arc on DAG reflects P(High).")
    st.markdown(f"""<div style="background:{bg6};border:1px solid {bc6}44;border-radius:14px;
    padding:1rem 1.5rem;text-align:center;margin-bottom:1.2rem">
    <div style="font-size:.75rem;color:{bc6}">Node 20 — Dangerous Offender designation risk</div>
    <div style="font-size:2.8rem;font-weight:700;font-family:monospace;color:{bc6}">{dp6*100:.1f}%</div>
    <div style="font-size:.9rem;font-weight:600;color:{bc6}">{bl6}</div></div>""",unsafe_allow_html=True)
    cols4=st.columns(4)
    for i,nid in enumerate(n for n in range(1,21) if n!=20):
        m=NODE_META[nid];col=TC[m["type"]];p=P.get(nid,.5)
        with cols4[i%4]:
            st.markdown(f"""<div style="background:{col}18;border:1px solid {col}33;border-radius:8px;
            padding:.55rem .7rem;margin-bottom:.4rem">
            <div style="font-size:.65rem;color:{col};font-weight:700">N{nid} — {m['short']}</div>
            <div style="font-size:1.1rem;font-weight:700;font-family:monospace;color:{col}">{p*100:.1f}%</div>
            <div style="height:4px;background:#eee;border-radius:2px;margin-top:3px">
              <div style="width:{p*100:.0f}%;height:100%;background:{col};border-radius:2px"></div>
            </div></div>""",unsafe_allow_html=True)

# ── T7: QBism + Bloch sphere ─────────────────────────────────────────────────
with TABS[10]:
    st.markdown("### ⚛️ Quantum Bayesianism (QBism) diagnostic layer")
    st.caption("Appendix Q: *The Limits of Classical Bayesian Inference in Legally Distorted Systems* · Busemeyer & Bruza (2012) · Wojciechowski (2023)")
    st.info("This layer does **not** alter the VE posterior. It identifies epistemic conditions — cognitive and structural — that require heightened scrutiny in the legal reasoning process.")

    # ── Live state: recompute from current posteriors every render ─────────────
    diags = st.session_state.qdiags
    dn7   = P[20]
    rw    = sum(P.get(n, .5) for n in [2, 3, 4, 18]) / 4
    mw    = sum(P.get(n, .5) for n in [5, 6, 10, 12, 14]) / 5
    si    = diags.get("superposition_index", .5) if diags else abs(dn7 - 0.5) * 2
    theta_deg = np.degrees(np.arccos(np.clip(1 - 2*dn7, -1, 1)))
    phi_deg   = float(np.degrees(np.arctan2(rw, mw))) % 360

    # ── Animated Bloch sphere (HTML/JS canvas) ────────────────────────────────
    # Pre-compute the state vector endpoint for the current belief state
    import json
    bloch_state = json.dumps({
        "theta": float(np.radians(theta_deg)),
        "phi":   float(np.radians(phi_deg)),
        "risk":  float(dn7),
        "si":    float(si),
        "rw":    float(rw),
        "mw":    float(mw),
    })

    bloch_html = f"""
<div style="display:flex;flex-direction:column;align-items:center">
  <canvas id="bloch" width="570" height="570"
    style="border-radius:14px;background:#ffffff;border:1px solid #e8e8e8;
           box-shadow:0 2px 12px rgba(0,0,0,0.08)"></canvas>
  <div id="bloch-label"
    style="font-family:monospace;font-size:13px;color:#555;margin-top:6px;text-align:center"></div>
</div>
<script>
(function(){{
  const S = {bloch_state};
  const canvas = document.getElementById("bloch");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W=570, H=570, cx=285, cy=285, R=210;

  const C_RISK = "#C0392B", C_MIT = "#1A6B35", C_POLE = "#1B2A4A", C_MID = "#666";
  const riskCol = S.risk>=0.55 ? "#C0392B" : S.risk>=0.35 ? "#B8850A" : "#1A6B35";

  // Full 3D rotation: Y-axis (azimuthal) + X-axis (polar tilt)
  // This gives authentic Bloch-sphere precession in 3D
  function proj(x, y, z, ry, rx) {{
    // 1. Rotate around Y (azimuthal — left/right)
    let x1 = x*Math.cos(ry) - z*Math.sin(ry);
    let y1 = y;
    let z1 = x*Math.sin(ry) + z*Math.cos(ry);
    // 2. Rotate around X (polar tilt — forward/back)
    let x2 = x1;
    let y2 = y1*Math.cos(rx) - z1*Math.sin(rx);
    let z2 = y1*Math.sin(rx) + z1*Math.cos(rx);
    // 3. Perspective
    const f = 3.2;
    return [cx + x2*R*f/(f+z2+2), cy - y2*R*f/(f+z2+2), z2];
  }}

  function draw(ry, rx) {{
    ctx.clearRect(0,0,W,H);

    // Sphere fill gradient
    const g = ctx.createRadialGradient(cx-65,cy-65,20,cx,cy,R+10);
    g.addColorStop(0,"rgba(205,215,230,0.50)");
    g.addColorStop(1,"rgba(238,241,248,0.10)");
    ctx.beginPath(); ctx.arc(cx,cy,R,0,Math.PI*2);
    ctx.fillStyle=g; ctx.fill();
    ctx.strokeStyle="rgba(0,0,0,0.15)"; ctx.lineWidth=1.5; ctx.stroke();

    // Latitude rings
    for(let lat=-60;lat<=60;lat+=30){{
      const lr=Math.cos(lat*Math.PI/180), ly=Math.sin(lat*Math.PI/180);
      ctx.beginPath(); let fi=true;
      for(let a=0;a<=360;a+=3){{
        const r=a*Math.PI/180;
        const [sx,sy]=proj(lr*Math.cos(r),ly,lr*Math.sin(r),ry,rx);
        fi?(ctx.moveTo(sx,sy),fi=false):ctx.lineTo(sx,sy);
      }}
      ctx.closePath();
      ctx.strokeStyle=lat===0?"rgba(0,0,0,0.22)":"rgba(0,0,0,0.07)";
      ctx.lineWidth=lat===0?1.3:0.7; ctx.stroke();
    }}

    // Meridians
    for(let lon=0;lon<180;lon+=45){{
      const lr2=lon*Math.PI/180;
      ctx.beginPath(); let fi2=true;
      for(let a=0;a<=360;a+=3){{
        const r=a*Math.PI/180;
        const [sx,sy]=proj(Math.sin(r)*Math.cos(lr2),Math.cos(r),Math.sin(r)*Math.sin(lr2),ry,rx);
        fi2?(ctx.moveTo(sx,sy),fi2=false):ctx.lineTo(sx,sy);
      }}
      ctx.strokeStyle="rgba(0,0,0,0.05)"; ctx.lineWidth=0.7; ctx.stroke();
    }}

    // Horizontal axes (rotate with sphere)
    const [ocx,ocy]=proj(0,0,0,ry,rx);
    const [rx1,ry1]=proj(0.85,0,0,ry,rx);
    const [mx1,my1]=proj(-0.85,0,0,ry,rx);
    ctx.beginPath(); ctx.moveTo(ocx,ocy); ctx.lineTo(rx1,ry1);
    ctx.strokeStyle=C_RISK+"88"; ctx.lineWidth=1.1;
    ctx.setLineDash([5,4]); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle=C_RISK; ctx.font="bold 12px -apple-system,sans-serif";
    ctx.fillText("Risk",rx1+5,ry1+4);
    ctx.beginPath(); ctx.moveTo(ocx,ocy); ctx.lineTo(mx1,my1);
    ctx.strokeStyle=C_MIT+"88"; ctx.lineWidth=1.1;
    ctx.setLineDash([5,4]); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle=C_MIT; ctx.font="bold 12px -apple-system,sans-serif";
    const mw=ctx.measureText("Mitigation").width;
    ctx.fillText("Mitigation",mx1-mw-5,my1+4);

    // Vertical axis (also rotates in 3D)
    const [ap1,ap2]=proj(0,0.85,0,ry,rx);
    const [an1,an2]=proj(0,-0.85,0,ry,rx);
    ctx.beginPath(); ctx.moveTo(ocx,ocy); ctx.lineTo(ap1,ap2);
    ctx.strokeStyle=C_POLE+"55"; ctx.lineWidth=1.1;
    ctx.setLineDash([5,4]); ctx.stroke(); ctx.setLineDash([]);
    ctx.beginPath(); ctx.moveTo(ocx,ocy); ctx.lineTo(an1,an2);
    ctx.strokeStyle=C_MID+"55"; ctx.lineWidth=1.1;
    ctx.setLineDash([5,4]); ctx.stroke(); ctx.setLineDash([]);

    // Pole labels — attached to the rotated pole positions
    const [np1,np2]=proj(0,1.04,0,ry,rx);
    const [sp1,sp2]=proj(0,-1.04,0,ry,rx);
    ctx.textAlign="center";
    ctx.fillStyle=C_POLE; ctx.font="bold 12px -apple-system,sans-serif";
    ctx.fillText("|DO\u27e9  P=1.0",np1,np2-10);
    ctx.fillStyle=C_MID; ctx.font="12px -apple-system,sans-serif";
    ctx.fillText("|\u00acDO\u27e9  P=0.0",sp1,sp2+20);
    ctx.textAlign="left";

    // State vector — in world space, same 3D rotation applied
    const th=S.theta, ph=S.phi;
    const svx=Math.sin(th)*Math.cos(ph);
    const svy=Math.cos(th);
    const svz=Math.sin(th)*Math.sin(ph);
    const [ovx,ovy]=proj(0,0,0,ry,rx);
    const [vpx,vpy]=proj(svx*0.92,svy*0.92,svz*0.92,ry,rx);

    // Glow
    ctx.shadowColor=riskCol+"44"; ctx.shadowBlur=16;
    ctx.beginPath(); ctx.moveTo(ovx,ovy); ctx.lineTo(vpx,vpy);
    ctx.strokeStyle=riskCol; ctx.lineWidth=4; ctx.stroke();
    ctx.shadowBlur=0;

    // Arrowhead
    const ang2=Math.atan2(vpy-ovy,vpx-ovx);
    ctx.beginPath();
    ctx.moveTo(vpx,vpy);
    ctx.lineTo(vpx-13*Math.cos(ang2-0.38),vpy-13*Math.sin(ang2-0.38));
    ctx.lineTo(vpx-13*Math.cos(ang2+0.38),vpy-13*Math.sin(ang2+0.38));
    ctx.closePath(); ctx.fillStyle=riskCol; ctx.fill();

    // Vector label with pill
    const lbl=`|\u03c8\u27e9  P(DO) = ${{(S.risk*100).toFixed(1)}}%`;
    ctx.font="bold 13px -apple-system,sans-serif";
    const lw=ctx.measureText(lbl).width;
    const lx=vpx>cx ? vpx+12 : vpx-lw-12;
    const ly=vpy<90 ? vpy+22 : vpy-10;
    ctx.fillStyle="rgba(255,255,255,0.90)";
    ctx.fillRect(lx-3,ly-14,lw+6,19);
    ctx.fillStyle=riskCol; ctx.fillText(lbl,lx,ly);

    // Equatorial superposition ring
    if(S.si>0.6){{
      ctx.beginPath(); let fi3=true;
      for(let a=0;a<=360;a+=4){{
        const r=a*Math.PI/180;
        const [sx,sy]=proj(Math.cos(r),0,Math.sin(r),ry,rx);
        fi3?(ctx.moveTo(sx,sy),fi3=false):ctx.lineTo(sx,sy);
      }}
      ctx.closePath();
      ctx.strokeStyle="#B8850A55"; ctx.lineWidth=2;
      ctx.setLineDash([4,4]); ctx.stroke(); ctx.setLineDash([]);
    }}

    // Centre dot
    ctx.beginPath(); ctx.arc(cx,cy,4,0,Math.PI*2);
    ctx.fillStyle="#bbb"; ctx.fill();

    // Sub-label
    document.getElementById("bloch-label").textContent =
      "\u03b8 = "+(S.theta*180/Math.PI).toFixed(1)+"\u00b0  \u00b7  "
      +"\u03c6 = "+(S.phi*180/Math.PI).toFixed(1)+"\u00b0  \u00b7  "
      +"SI = "+S.si.toFixed(3);
  }}

  // ── 3D precession animation ──────────────────────────────────────────────
  // Mimics the physical precession of a spin-1/2 particle on the Bloch sphere:
  //   - Primary: slow continuous rotation around Z (vertical) axis  — azimuthal precession
  //   - Secondary: gentle sinusoidal tilt around X axis             — nutation / latitude wobble
  // Together these trace an elegant looping path characteristic of genuine
  // Bloch-sphere dynamics under a static magnetic field.
  let t0=null;
  function animate(ts){{
    if(!t0) t0=ts;
    const e=(ts-t0)/1000;                 // seconds elapsed
    const ry = (e * 2*Math.PI/20);        // full Y rotation every 20s
    const rx = 0.28*Math.sin(e*2*Math.PI/9);  // ±16° X tilt, period 9s
    draw(ry, rx);
    requestAnimationFrame(animate);
  }}
  requestAnimationFrame(animate);
}})();
</script>
"""

    # ── Layout: animated sphere + legend + state ──────────────────────────────
    qb1, qb2 = st.columns([3, 2])

    with qb1:
        st.markdown("#### Bloch sphere — quantum belief state |ψ⟩")
        st.caption("The state vector rotates slowly to illustrate the superposition of belief states. North pole = fully collapsed to DO (P=1). South pole = fully collapsed to no DO (P=0). Equator = maximum pre-decisional ambiguity (P=0.5).")
        st.components.v1.html(bloch_html, height=620, scrolling=False)

    with qb2:
        st.markdown("#### State vector")
        from quantum_diagnostics import density_matrix_summary as _dms
        _dm = _dms(dn7)
        state_col = "#A32D2D" if dn7>=0.55 else "#BA7517" if dn7>=0.35 else "#3B6D11"
        st.markdown(
            f"<div style='background:#f8f8f8;border-radius:10px;padding:.8rem 1rem;margin-bottom:.6rem'>"
            f"<div style='font-size:.72rem;color:#888;margin-bottom:3px'>Node 20 — DO designation risk</div>"
            f"<div style='font-size:1.8rem;font-weight:800;font-family:monospace;color:{state_col}'>"
            f"{dn7*100:.1f}%</div>"
            f"<div style='font-size:.8rem;color:#555;margin-top:4px'>"
            f"θ = {theta_deg:.1f}° &nbsp;·&nbsp; φ = {phi_deg:.1f}° &nbsp;·&nbsp; SI = {si:.3f}</div>"
            f"</div>",
            unsafe_allow_html=True)

        # ── Density matrix — always visible ──────────────────────────────────
        st.markdown(
            f"<div style='background:#F7F5F2;border:1px solid #E0DDD6;border-radius:8px;"
            f"padding:.65rem 1rem;margin-bottom:.5rem;font-size:.78rem'>"
            f"<div style='font-weight:700;color:#1B2A4A;margin-bottom:4px'>Density matrix ρ</div>"
            f"<div style='font-family:monospace;color:#333;margin-bottom:4px'>"
            f"ρ = [[{_dm['rho'][0][0]:.3f}, &nbsp;{_dm['rho'][0][1]:.3f}]<br>"
            f"&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;[{_dm['rho'][1][0]:.3f}, &nbsp;{_dm['rho'][1][1]:.3f}]]"
            f"</div>"
            f"<div style='color:#666'>"
            f"Coherence: <b>{_dm['coherence']}</b> &nbsp;·&nbsp; "
            f"Purity Tr(ρ²): <b>{_dm['purity']}</b><br>"
            f"<span style='color:#888;font-style:italic'>{_dm['interpretation']}</span>"
            f"</div></div>",
            unsafe_allow_html=True)

        # ── Tasteful legend ───────────────────────────────────────────────────
        st.markdown("#### Legend")
        legend_items = [
            ("θ (theta)", "Polar angle from North Pole. θ=0° means P(DO)=1.0 (fully resolved to designation). θ=180° means P(DO)=0.0. θ=90° means P=0.5, maximum superposition.", "#185FA5"),
            ("φ (phi)", "Azimuthal angle encoding the balance between the risk narrative (Node 2/3/4/18 aggregate) and the mitigation/distortion narrative (Node 5/6/10/12/14).", "#534AB7"),
            ("|ψ⟩ (psi)", "The belief state vector. Its position on the sphere encodes both the probability estimate and the epistemic confidence in that estimate.", "#1B2A4A"),
            ("SI — Superposition index", "Measures how far the belief state is from a classical resolved answer. SI=1.0 means maximum superposition (equator). SI=0.0 means fully resolved (pole). High SI signals the legal system is operating in a zone of genuine epistemic ambiguity.", "#BA7517"),
            ("|DO⟩ / |¬DO⟩", "The two basis states: North Pole = certain DO designation, South Pole = certain no designation. Classical probability lives on this axis. The QBism layer asks whether the system has left this axis.", "#A32D2D"),
            ("Equatorial ring", "Appears when SI > 0.6 — marks the zone of maximum pre-decisional ambiguity. Per AQ.3.3.5.2 this should be preserved as a stable epistemic condition, not artificially collapsed by the model.", "#BA7517"),
            ("ρ — Density matrix", "The 2×2 matrix encoding the full belief state. Diagonal entries are P(DO) and P(¬DO). Off-diagonal entries are the coherence terms — non-zero coherence means the belief state is genuinely superposed, not merely uncertain. A diagonal ρ (coherence = 0) is a classically resolved state. Reference: Nielsen & Chuang (2000) §2.4; Busemeyer & Bruza (2012) §2.3.", "#0F6E56"),
            ("Coherence", "The off-diagonal term of ρ — √(P(DO) · P(¬DO)). Maximum at P=0.5 (0.500), zero at the poles. Measures how much the belief state is genuinely holding both conclusions simultaneously, as opposed to simply being uncertain between them. A court deciding on a high-coherence belief state is resolving ambiguity the evidence has not resolved.", "#0F6E56"),
            ("Purity Tr(ρ²)", "Ranges from 0.5 (maximally mixed — maximum uncertainty) to 1.0 (pure state — fully resolved). Purity below 0.75 indicates the belief state is insufficiently resolved to support a high-confidence designation. The VE posterior may be numerically precise while the underlying epistemic state remains impure. This is the thesis's core claim about the limits of classical inference in distorted legal systems.", "#0F6E56"),
        ]
        for term, defn, col in legend_items:
            st.markdown(
                f"<div style='border-left:3px solid {col};padding:.35rem .7rem;"
                f"margin-bottom:.4rem;background:#fafafa;border-radius:0 6px 6px 0'>"
                f"<div style='font-size:.78rem;font-weight:700;color:{col}'>{term}</div>"
                f"<div style='font-size:.73rem;color:#555;line-height:1.4'>{defn}</div>"
                f"</div>",
                unsafe_allow_html=True)

        # Comparison chart (static matplotlib)
        if diags:
            fc = draw_comparison_chart(dn7, dn7, si)
            st.pyplot(fc, use_container_width=True)

        # ── Why QBism over classical? ─────────────────────────────────────────
        with st.expander("❓ Why quantum values alongside classical Bayesian?", expanded=False):
            # Pre-compute dynamic values to avoid format() conflicts with markdown tables
            _si_str   = f"{si:.3f}"
            _dn7_str  = f"{dn7*100:.1f}"
            _si_state = "well resolved" if si > 0.7 else "in moderate superposition" if si > 0.4 else "near maximum pre-decisional ambiguity"
            st.markdown(f"""
**Classical Bayesian inference** (Variable Elimination — what Node 20 computes) gives you a single
probability: *P(DO designation) = {_dn7_str}%*. This is mathematically rigorous and the core of PARVIS.

**But it has a structural limitation in legal settings:** it treats each node's posterior as a stable,
independent belief state. In reality, the legal reasoning process is subject to:

| Classical assumption | What actually happens in DO proceedings |
|---|---|
| Priors are independent | Distorted priors propagate through the network (Bail-denial → coercive plea → conviction → record) |
| Evidence is commutative | The *order* evidence is presented alters judicial belief (Busemeyer & Bruza 2012 §4.3) |
| Context is fixed | The same Gladue factor carries different weight depending on which other factors surround it |
| Belief is resolved | Sentencing courts are required to decide even when epistemic conditions are genuinely ambiguous |

**QBism (Quantum Bayesianism)** treats the belief state as a *superposition* — the judge holds
both |DO⟩ and |¬DO⟩ simultaneously until the moment of decision. This is not a metaphor: it
generates measurable predictions about non-commutativity and contextual interference that
classical Bayes cannot.

**The Bloch sphere encodes this:**
- The **state vector |ψ⟩** sits on the sphere. Its polar angle θ encodes the classical probability
  (P(DO) = cos²(θ/2)), while its azimuthal angle φ and distance from the poles encode *how resolved*
  that belief actually is.
- **Superposition index (SI) = |2·P - 1|** measures distance from the equator. SI=0 = maximum
  ambiguity. SI=1 = fully resolved. Current SI = **{_si_str}** — the system is **{_si_state}**.

**The diagnostic value is not in changing the number.** Node 20 stays at {_dn7_str}%. The value is
in identifying whether the conditions that produced that number are epistemically stable — or whether
the system has produced a precise answer from imprecise foundations.

*Thesis reference: Appendix Q §AQ.3.3 — The four diagnostic conditions (prior contamination, order
effects, contextual interference, belief stasis) each represent a departure from the classical
independence assumption that Variable Elimination requires to be valid.*
            """)

    # ── Diagnostic conditions ─────────────────────────────────────────────────
    if diags:
        st.markdown("---")
        ov = diags.get("overall_flag", "none")
        cls = {"high":     "qh;background:#FCEBEB;color:#A32D2D;border-left:3px solid #A32D2D",
               "moderate": "qh;background:#FAEEDA;color:#BA7517;border-left:3px solid #BA7517",
               "none":     "qh;background:#EAF3DE;color:#3B6D11;border-left:3px solid #3B6D11"}.get(ov, "qh")
        st.markdown(f"<div class='{cls}'><b>Overall: {ov.upper()}</b> — {diags.get('summary','')}</div>",
                    unsafe_allow_html=True)
        st.markdown("#### Diagnostic conditions")
        for ttl, key, doc in [
            ("1. Prior contamination",     "prior_contamination",    "AQ.3.3.2 — Distorted priors propagated, not corrected"),
            ("2. Order effects",           "order_effects",          "AQ.3.3.3 — M₁M₂ρ ≠ M₂M₁ρ · sequence alters belief"),
            ("3. Contextual interference", "contextual_interference","AQ.3.3.4 — P(H|C₁) ≠ P(H|C₂) · Kochen-Specker"),
            ("4. Belief stasis",           "belief_stasis",          "AQ.3.3.4 — SCE acknowledged but inert"),
        ]:
            d = diags.get(key, {}); sev = d.get("severity", "none")
            cs2 = {"high":     "qh;background:#FCEBEB;color:#A32D2D;border-left:3px solid #A32D2D",
                   "moderate": "qh;background:#FAEEDA;color:#BA7517;border-left:3px solid #BA7517",
                   "none":     "qh;background:#EAF3DE;color:#3B6D11;border-left:3px solid #3B6D11"}.get(sev, "qh")
            with st.expander(f"{ttl} — {sev.upper()}"):
                st.markdown(f"<div class='{cs2}'>{doc}</div>", unsafe_allow_html=True)
                for item in d.get("items", []):
                    if isinstance(item, str): st.markdown(f"▸ {item}")
                    elif isinstance(item, dict):
                        for k, v in item.items(): st.markdown(f"**{k}:** {v}")
                if not d.get("items"): st.success("No conditions flagged.")
                st.caption(d.get("doctrine", ""))

        # ── Plain language NLP layer ──────────────────────────────────────────
        st.markdown("---")
        st.markdown("#### 🗣️ Plain language interpretation")
        st.caption("Translates the QBism diagnostic into plain English for judges, counsel, and lay readers. Requires an API key.")

        # API key resolution
        _plak = st.session_state.get("chat_ak", "")
        if not _plak:
            try: _plak = st.secrets.get("ANTHROPIC_API_KEY", "")
            except Exception: pass
        if not _plak:
            import os; _plak = os.environ.get("ANTHROPIC_API_KEY", "")

        if not _plak:
            st.warning("Enter your Anthropic API key in the Intake (Chat) tab — ⚙️ API settings — to enable plain language output.")
        else:
            if st.button("🗣️ Generate plain language report", key="qbism_plain_btn"):
                with st.spinner("Translating diagnostics into plain English…"):
                    try:
                        import anthropic as _ant
                        from quantum_diagnostics import build_plain_language_prompt, density_matrix_summary

                        _prompt = build_plain_language_prompt(diags, P)
                        _client = _ant.Anthropic(api_key=_plak)
                        _resp   = _client.messages.create(
                            model="claude-opus-4-5",
                            max_tokens=1200,
                            messages=[{"role": "user", "content": _prompt}]
                        )
                        _plain_text = _resp.content[0].text
                        st.session_state["qbism_plain"] = _plain_text

                        # Also store density matrix summary
                        _dm = density_matrix_summary(P[20])
                        st.session_state["qbism_dm"] = _dm

                    except Exception as _ex:
                        st.error(f"Error generating plain language report: {_ex}")

            # Display cached plain language output
            if st.session_state.get("qbism_plain"):
                _dm = st.session_state.get("qbism_dm", {})
                # Density matrix callout
                if _dm:
                    st.markdown(
                        f"<div style='background:#F7F5F2;border:1px solid #E0DDD6;border-radius:8px;"
                        f"padding:.6rem 1rem;margin-bottom:.8rem;font-size:.8rem;font-family:monospace'>"
                        f"<b>Density matrix ρ</b> &nbsp;·&nbsp; "
                        f"Coherence: {_dm['coherence']} &nbsp;·&nbsp; "
                        f"Purity: {_dm['purity']} &nbsp;·&nbsp; "
                        f"{_dm['interpretation']}<br>"
                        f"ρ = [[{_dm['rho'][0][0]:.3f}, {_dm['rho'][0][1]:.3f}], "
                        f"[{_dm['rho'][1][0]:.3f}, {_dm['rho'][1][1]:.3f}]]"
                        f"</div>",
                        unsafe_allow_html=True
                    )
                # Plain language report
                st.markdown(
                    f"<div style='background:#FDFCFA;border:1px solid #E8E4DC;border-radius:12px;"
                    f"padding:1.2rem 1.4rem;line-height:1.7'>"
                    f"{st.session_state['qbism_plain'].replace(chr(10), '<br>')}"
                    f"</div>",
                    unsafe_allow_html=True
                )
                # Download button
                st.download_button(
                    "📄 Download plain language report (.txt)",
                    data=st.session_state["qbism_plain"].encode(),
                    file_name=f"PARVIS_QBism_PlainLanguage_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                    mime="text/plain",
                    key="qbism_plain_dl"
                )
    else:
        st.info("Run inference on any tab to populate the QBism diagnostics. The state vector above updates in real time as you adjust case profile settings.")

# ── T8: Document analysis ─────────────────────────────────────────────────────
with TABS[8]:
    st.markdown("### Document analysis")
    st.caption("Upload legal documents for Tetrad-grounded analysis. The LLM provides guidance — **you retain full discretion**.")
    st.info("**Supported:** Gladue reports · IRCA reports · PCL-R/Static-99R assessments · Prior decisions · Transcripts · Bail records · Trauma assessments · Ineffective assistance records")
    # Provider selector — backward-compatible, Claude is default
    col_prov, col_key = st.columns([1, 2])
    with col_prov:
        provider = st.selectbox(
            "AI provider",
            ["claude", "openai", "gemini"],
            format_func=lambda x: {
                "claude":  "Claude (Anthropic) ★ recommended",
                "openai":  "GPT-4o (OpenAI)",
                "gemini":  "Gemini 1.5 Pro (Google)",
            }[x],
            key="doc_provider",
        )
    with col_key:
        key_label = {"claude":"Anthropic API key","openai":"OpenAI API key","gemini":"Google API key"}.get(provider,"API key")
        ak = st.text_input(f"{key_label} (optional — uses Streamlit secrets if blank)",
                           type="password", key="ak")
    up=st.file_uploader("Upload document",type=["txt","pdf","docx"],key="doc_up")
    if up:
        # ── Jurisdiction override (stare decisis layer) ────────────────────
        # Auto-detect runs if either dropdown is left on "Auto-detect".
        # Explicit selection forces that value rather than inference from text.
        col_prov_j, col_lvl_j = st.columns(2)
        with col_prov_j:
            prov_choice = st.selectbox(
                "Document jurisdiction",
                ["Auto-detect", "ON — Ontario", "BC — British Columbia",
                 "AB — Alberta", "QC — Quebec", "SK — Saskatchewan",
                 "MB — Manitoba", "NS — Nova Scotia", "NB — New Brunswick",
                 "NL — Newfoundland and Labrador", "PE — Prince Edward Island",
                 "YT — Yukon", "NT — Northwest Territories", "NU — Nunavut"],
                key="doc_prov",
                help="Province the document originates from. Affects binding "
                     "force of cited authorities under Canadian stare decisis. "
                     "Leave on Auto-detect to infer from document text.",
            )
        with col_lvl_j:
            lvl_choice = st.selectbox(
                "Court level",
                ["Auto-detect", "CA — Court of Appeal",
                 "SC — Superior trial court (KB/QB/SC)",
                 "PC — Provincial/inferior court"],
                key="doc_lvl",
                help="Court level of the document. Superior trial courts are "
                     "called King's Bench (AB/SK/MB/NB), Superior Court of "
                     "Justice (ON), or Supreme Court of [Province] (BC/NS/NL/PE).",
            )
        dt_override=st.selectbox("Document type",["Auto-detect","Gladue report","IRCA",
            "Psychometric (PCL-R)","Psychometric (Static-99R)","FASD assessment",
            "Bail hearing record","Prior sentencing decision","Court transcript",
            "Ineffective assistance record","Trauma assessment","Other legal document"],key="dt_ov")
        if st.button("Analyze against Tetrad framework",type="primary",key="ana"):
            try:
                from document_analyzer import extract_text_from_upload,analyze_document
                up.seek(0)
                with st.spinner("Analyzing against Tetrad framework..."):
                    content,auto_type=extract_text_from_upload(up)
                    dt=auto_type if dt_override=="Auto-detect" else dt_override
                    # Resolve jurisdiction overrides — None triggers auto-detect
                    doc_jur_arg = None if prov_choice == "Auto-detect" else prov_choice.split(" — ")[0].lower()
                    doc_lvl_arg = None if lvl_choice == "Auto-detect" else lvl_choice.split(" — ")[0].lower()
                    result=analyze_document(content,dt,ak or None,provider=provider,
                                            doc_jurisdiction=doc_jur_arg, doc_level=doc_lvl_arg)
                st.success(f"Complete · {dt} · {result.get('_provider',provider).upper()} · Framework: {result.get('applicable_framework','?').upper()} · Connection: {result.get('connection_assessment','?')}")
                st.markdown(f"*{result.get('document_summary','')}*")
                # ── Stare decisis: jurisdiction and splits ───────────────
                sd = result.get("stare_decisis", {}) or {}
                sd_jur = sd.get("document_jurisdiction")
                sd_lvl = sd.get("document_court_level")
                sd_src = sd.get("jurisdiction_source", "undetermined")
                if sd_jur or sd_lvl:
                    _PROV_NAMES = {"federal":"Federal","on":"Ontario","bc":"British Columbia",
                                   "ab":"Alberta","qc":"Quebec","sk":"Saskatchewan",
                                   "mb":"Manitoba","ns":"Nova Scotia","nb":"New Brunswick",
                                   "nl":"Newfoundland and Labrador","pe":"Prince Edward Island",
                                   "yt":"Yukon","nt":"Northwest Territories","nu":"Nunavut"}
                    _LVL_NAMES = {"ca":"Court of Appeal","sc":"superior trial court",
                                  "pc":"provincial/inferior court"}
                    jur_label = _PROV_NAMES.get(sd_jur, sd_jur or "undetermined")
                    lvl_label = _LVL_NAMES.get(sd_lvl, sd_lvl or "undetermined")
                    src_color = "#3B6D11" if sd_src.startswith("explicit") else "#BA7517" if "high" in sd_src else "#888"
                    st.markdown(
                        f"<div style='background:#f8f6f1;border-left:3px solid {src_color};"
                        f"padding:8px 14px;margin:8px 0;border-radius:0 6px 6px 0;font-size:13px'>"
                        f"<b style='color:#1F3A5F'>Stare decisis — document context</b><br>"
                        f"<span style='color:#555'>Jurisdiction: <b>{jur_label}</b> · "
                        f"Court level: <b>{lvl_label}</b> · "
                        f"<span style='color:{src_color}'>source: {sd_src}</span></span>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.info("Document jurisdiction could not be determined. "
                            "Cross-province binding force cannot be computed for this analysis. "
                            "Use the Document jurisdiction dropdown above to set it manually.")
                # Inter-provincial splits — high-value diagnostic
                splits = sd.get("inter_provincial_splits", []) or []
                for spl in splits:
                    provs = ", ".join(p.upper() for p in spl.get("provinces", []))
                    st.warning(
                        f"⚖️  **Inter-provincial CA split detected** ({provs}) — "
                        f"{spl.get('note','')}"
                    )
                # ── Binding force table for all Tetrad authorities ───────
                if sd_jur:
                    try:
                        from stare_decisis import classify_authorities_for_prompt, BindingForce
                        _TETRAD_CITS = [
                            "R v Gladue 1999 1 SCR 688",
                            "R v Ipeelee 2012 SCC 13",
                            "R v Morris 2021 ONCA 680",
                            "R v Ellis 2022 BCCA 278",
                            "Ewert v Canada 2018 SCC 30",
                            "R v Boutilier 2017 SCC 64",
                            "R v Natomagan 2022 ABCA 48",
                            "R v Le 2019 SCC 34",
                            "R v Antic 2017 SCC 27",
                        ]
                        bf_rows = classify_authorities_for_prompt(sd_jur, sd_lvl, _TETRAD_CITS)
                        if bf_rows:
                            _BF_COL = {
                                "binding":             ("#3B6D11","BINDING"),
                                "strongly_persuasive": ("#BA7517","STRONGLY PERSUASIVE"),
                                "persuasive":          ("#888888","PERSUASIVE"),
                                "under_review":        ("#185FA5","UNDER REVIEW"),
                                "not_applicable":      ("#A32D2D","OVERRULED"),
                                "unknown":             ("#aaaaaa","UNCLASSIFIED"),
                            }
                            with st.expander("⚖️ Tetrad binding force — relative to this document", expanded=True):
                                st.caption(f"Binding force of Tetrad authorities on a **{lvl_label}** in **{jur_label}**")
                                for row in bf_rows:
                                    force = row.get("binding_force","unknown")
                                    fc, fl = _BF_COL.get(force, ("#aaa","UNCLASSIFIED"))
                                    badge = (f"<span style='background:{fc};color:white;font-size:10px;"
                                             f"font-weight:700;padding:2px 8px;border-radius:3px;"
                                             f"margin-right:8px;letter-spacing:.4px'>{fl}</span>")
                                    yr = f" [{row.get('year','')}]" if row.get('year') else ""
                                    st.markdown(
                                        f"<div style='padding:4px 0;border-bottom:1px solid #eee'>"
                                        f"{badge}<span style='font-size:13px;font-style:italic'>"
                                        f"{row.get('citation','')}{yr}</span></div>",
                                        unsafe_allow_html=True)
                    except Exception as _se:
                        pass

                st.markdown("#### Suggested node adjustments")
                acc=dict(st.session_state.doc_adj)
                sig={k:v for k,v in result.get("nodes",{}).items() if abs(v.get("delta",0))>.02 and v.get("confidence",0)>.1}
                if sig:
                    for ns,nd in sig.items():
                        nid=int(ns);m=NODE_META.get(nid);col=TC.get(m.get("type","risk"),"#888") if m else "#888"
                        with st.expander(f"N{nid}: {m['name'] if m else '?'} — {'↑' if nd['delta']>0 else '↓'} {abs(nd['delta']):.2f} (conf {nd['confidence']:.0%})"):
                            st.markdown(f"**Reasoning:** {nd.get('reasoning','')}")
                            # Binding-force badges for each citation
                            _BF_STYLES = {
                                "binding":              ("#3B6D11", "BINDING"),
                                "strongly_persuasive":  ("#BA7517", "STRONGLY PERSUASIVE"),
                                "persuasive":           ("#888888", "PERSUASIVE"),
                                "under_review":         ("#185FA5", "UNDER REVIEW"),
                                "not_applicable":       ("#A32D2D", "NOT APPLICABLE"),
                                "unknown":              ("#aaaaaa", "UNCLASSIFIED"),
                            }
                            try:
                                from stare_decisis import classify_authority, binding_force as _bf
                                _sd_ready = True
                            except Exception:
                                _sd_ready = False
                            for c in nd.get("citations",[])[:3]:
                                badge_html = ""
                                if _sd_ready and sd_jur:
                                    try:
                                        meta = classify_authority(c)
                                        force = _bf(sd_jur, sd_lvl, meta)
                                        bcol, blabel = _BF_STYLES.get(force, _BF_STYLES["unknown"])
                                        badge_html = (
                                            f"<span style='background:{bcol};color:white;"
                                            f"font-size:10px;font-weight:600;padding:2px 7px;"
                                            f"border-radius:3px;letter-spacing:.5px;"
                                            f"margin-right:6px;vertical-align:middle'>{blabel}</span>"
                                        )
                                    except Exception:
                                        pass
                                st.markdown(f"{badge_html}> *{c}*", unsafe_allow_html=True)
                            if st.checkbox(f"Accept adjustment for N{nid}",key=f"acc_{nid}_{len(st.session_state.doc_res)}"): acc[nid]=nd["delta"]
                            elif nid in acc: del acc[nid]
                    st.session_state.doc_adj=acc
                else: st.info("No significant adjustments identified.")
                for flag in result.get("doctrinal_flags",[]): st.warning(flag)
                if result.get("ewert_concern"): st.error("⚠️ Ewert concern flagged")
                st.session_state.doc_res.append(result)
                run_inf()
                # ── CanLII live case law ──────────────────────────────────
                flagged=[int(k) for k,v in sig.items() if abs(v.get("delta",0))>0.02]
                if CANLII_ON and canlii_ok() and flagged:
                    st.markdown("---")
                    st.markdown("#### 🔍 Live CanLII — recent decisions on flagged nodes")
                    st.caption("Querying CanLII for recent cases on the same doctrinal issues...")
                    for nid in flagged[:4]:
                        nm=NODE_META.get(nid,{}); col=TC.get(nm.get("type","distortion"),"#185FA5")
                        with st.spinner(f"Searching Node {nid}..."):
                            cas=search_node_developments(nid,max_results=4)
                        if cas:
                            st.markdown(f"<b style='color:{col}'>N{nid} — {nm.get('short','')}</b>",unsafe_allow_html=True)
                            for r in cas:
                                dt2=r.get("date","")[:10] or "—"
                                cit2=r.get("citation") or r.get("title","—")
                                ur=r.get("url","")
                                lnk=f"<a href='{ur}' target='_blank'>{cit2}</a>" if ur else cit2
                                st.markdown(f"<div style='font-size:12px;padding:2px 0;color:#555'>[{dt2}] {lnk}</div>",unsafe_allow_html=True)
                        else:
                            st.caption(f"N{nid}: No recent results found.")
                elif CANLII_ON and not canlii_ok():
                    st.info("Add **CANLII_API_KEY** to Streamlit secrets to enable live CanLII search.")
            except ImportError: st.error("Requires `anthropic` package in requirements.txt")
            except Exception as e: st.error(f"Error: {e}")
    if st.session_state.doc_adj:
        st.markdown("---\n#### Active document adjustments")
        for nid,d in st.session_state.doc_adj.items():
            m=NODE_META.get(nid,{})
            st.markdown(f"<span style='color:{TC.get(m.get('type','risk'),'#888')}'>●</span> N{nid} {m.get('name','')}: {'↑' if d>0 else '↓'} {abs(d):.2f}",unsafe_allow_html=True)
        if st.button("Clear document adjustments"): st.session_state.doc_adj={}; run_inf(); st.rerun()

    # ── Tetrad subsequent history tracker ─────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📡 Tetrad subsequent history — live from CanLII")
    st.caption("Tracks recent citing cases for Gladue, Morris, Ellis, Ewert, Natomagan, Boutilier, Ipeelee.")
    if CANLII_ON and canlii_ok():
        col_btn,col_yr=st.columns([2,1])
        with col_yr:
            since=st.selectbox("Since year",[2024,2023,2022,2021],index=1,key="tet_yr")
        with col_btn:
            run_tet=st.button("🔄 Check Tetrad for recent developments",key="tet_btn")
        if run_tet:
            with st.spinner("Querying CanLII..."):
                upd=get_tetrad_updates(since_year=since)
            if upd:
                for case_lbl,citing in upd.items():
                    with st.expander(f"📌 {case_lbl} — {len(citing)} recent citing case(s)"):
                        for c in citing[:6]:
                            cd=c.get("decisionDate","")[:10] or "—"
                            ct=c.get("title","—")
                            cu=c.get("url","")
                            lnk=f"<a href='{cu}' target='_blank'>{ct}</a>" if cu else ct
                            st.markdown(f"<div style='font-size:12px;padding:3px 0'><span style='color:#aaa'>[{cd}]</span> {lnk}</div>",unsafe_allow_html=True)
            else:
                st.success(f"No new citing cases found since {since}.")
        st.markdown("#### ⚡ Doctrine update alerts")
        st.caption("Nodes with actively evolving law — flagged in doctrine.py:")
        try:
            from doctrine import get_update_notes
            notes=get_update_notes()
            for nid,note in notes.items():
                nm=NODE_META.get(nid,{}); col=TC.get(nm.get("type","distortion"),"#185FA5")
                st.markdown(f"<div style='border-left:3px solid {col};padding:6px 12px;margin:4px 0;background:{col}11;border-radius:0 6px 6px 0'><b style='color:{col}'>N{nid} — {nm.get('short','')}</b><br><span style='font-size:12px'>{note}</span></div>",unsafe_allow_html=True)
        except Exception:
            st.caption("doctrine.py update notes unavailable.")
    else:
        st.markdown(
            "<div style='background:#FAEEDA;border:1px solid #BA751733;border-radius:8px;padding:12px 16px'>"
            "<b>CanLII not yet active.</b> To enable live Tetrad tracking:<br>"
            "1. Register free at <a href='https://api.canlii.org' target='_blank'>api.canlii.org</a><br>"
            "2. Add <code>CANLII_API_KEY = your-key</code> to Streamlit secrets<br>"
            "3. Redeploy — tracker activates automatically.</div>",
            unsafe_allow_html=True)

# ── T3: Intake (Chat) — PARVIS assistant ────────────────────────────────────
with TABS[2]:

    # ── Chat UI styling ───────────────────────────────────────────────────────
    st.markdown("""
<style>
/* ── Header ── */
.parvis-chat-header {
  display:flex; align-items:center; gap:12px;
  padding:.5rem 0 .7rem 0;
  border-bottom:1px solid rgba(0,0,0,.07);
  margin-bottom:.6rem;
}
.parvis-chat-title  { font-size:1.1rem; font-weight:700; color:#1B2A4A; }
.parvis-chat-subtitle { font-size:.73rem; color:#aaa; margin-top:1px; }
.parvis-node20-pill {
  margin-left:auto; font-size:.77rem; font-weight:700;
  padding:3px 12px; border-radius:20px;
}

/* ── Message rows ── */
[data-testid="stChatMessage"] {
  padding: .25rem 0 !important;
  gap: 8px !important;
}

/* ── USER messages — navy bubble right-aligned ── */
[data-testid="stChatMessage"][data-role="user"],
[data-testid="stChatMessageContent"] + [data-testid="stChatMessage"] {
  flex-direction: row-reverse !important;
}

/* Target user message content by avatar data attribute */
[data-testid="stChatMessage"]:has(img[alt="user avatar"]),
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
  flex-direction: row-reverse !important;
}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) [data-testid="stChatMessageContent"] {
  background: #1B2A4A !important;
  border-radius: 18px 4px 18px 18px !important;
  padding: .6rem 1rem !important;
  max-width: 78% !important;
  margin-left: auto !important;
  color: white !important;
  border: none !important;
}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) [data-testid="stChatMessageContent"] p,
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) [data-testid="stChatMessageContent"] * {
  color: white !important;
}

/* ── PARVIS messages — warm card left-aligned ── */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) [data-testid="stChatMessageContent"] {
  background: #FDFCFA !important;
  border: 1px solid #E8E4DC !important;
  border-radius: 4px 18px 18px 18px !important;
  padding: .6rem 1rem !important;
  max-width: 88% !important;
}

/* ── Proposal card ── */
.parvis-proposal {
  background:#F0F5FF; border-left:3px solid #185FA5;
  border-radius:0 8px 8px 0; padding:.5rem .8rem;
  margin:.4rem 0; font-size:.84rem;
}
</style>
""", unsafe_allow_html=True)

    # ── Session state ─────────────────────────────────────────────────────────
    if "chat_history"        not in st.session_state: st.session_state.chat_history = []
    if "chat_pending_action" not in st.session_state: st.session_state.chat_pending_action = None
    if "chat_ak"             not in st.session_state: st.session_state.chat_ak = ""
    if "voice_inject"        not in st.session_state: st.session_state.voice_inject = ""

    # ── Header row ────────────────────────────────────────────────────────────
    bl, bc, bg = rb(P[20])
    st.markdown(f"""
<div class="parvis-chat-header">
  <div>
    <div class="parvis-chat-title">💬 Intake (Chat)</div>
    <div class="parvis-chat-subtitle">Context-aware · {len(st.session_state.chat_history)//2} exchange(s) · Bayesian network live</div>
  </div>
  <div class="parvis-node20-pill" style="background:{bg};color:{bc};border:1px solid {bc}44">
    Node 20 &nbsp;{P[20]*100:.1f}% &nbsp;{bl}
  </div>
</div>""", unsafe_allow_html=True)

    # ── API settings (compact bar) ────────────────────────────────────────────
    with st.expander("⚙️ API settings", expanded=not st.session_state.chat_ak):
        ck1, ck2 = st.columns([3, 1])
        with ck1:
            st.session_state.chat_ak = st.text_input(
                "API key",
                type="password", value=st.session_state.chat_ak,
                key="chat_ak_input", label_visibility="collapsed",
                placeholder="Anthropic API key — leave blank if set in Streamlit secrets")
        with ck2:
            chat_provider = st.selectbox("Provider", ["claude", "openai", "gemini"],
                format_func=lambda x: {"claude": "Claude ★", "openai": "GPT-4o", "gemini": "Gemini"}[x],
                key="chat_provider", label_visibility="collapsed")

    # ── Single combined info expander ────────────────────────────────────────
    with st.expander("ℹ️ About PARVIS Chat", expanded=len(st.session_state.chat_history)==0):
        st.markdown("""
**This tab contains a Bayesian AI assistant** grounded in the PARVIS 20-node network. It does not hallucinate or confabulate in the way general LLMs do — it knows the current state of your network at all times and its purpose is to advise on reasonable values. The user remains in control of all inputs.

**What it can do:**
- Answer questions about any node value, doctrinal principle, or network output
- Explain *why* Node 20 is at its current level and which nodes are driving it
- Accept a plain-language case description and propose values across all tabs
- Suggest changes to the network — but only *propose* them; you confirm each one before anything changes

**How to use it:**
1. Type or dictate a case description or question in the input below
2. If PARVIS suggests a change, a confirmation card appears — nothing is written until you click ✅ Apply
3. Navigate to any other tab to verify and fine-tune the populated values

**Context-aware:** every message includes a live snapshot of all 20 node posteriors, active Gladue factors, Morris/Ellis SCE factors, criminal record, connection strength, and Node 20 output.

**Example prompts:**
> *"The offender is 42, Indigenous, from Northern Manitoba. Two prior assault convictions, bail denied for 9 months, Gladue report filed but the judge only cited it in passing. PCL-R score 22."*

> *"Why is Node 7 at 40% and what does that mean for the DO risk?"*

> *"If I remove the Ewert tool correction, what happens to Node 20?"*

**Voice:** click 🎤 Dictate, speak, then copy to the chat input below. **API key** required — enter it in ⚙️ API settings above.
        """)

    # ── Build PARVIS context ──────────────────────────────────────────────────
    def _build_context() -> str:
        Pa = st.session_state.posteriors
        cr = st.session_state.criminal_record
        cG = [f for f in GF if f["id"] in st.session_state.gladue_checked]
        cS = [f for f in SF if f["id"] in st.session_state.sce_checked]
        esc = st.session_state.cr_doc_adj.get("escalation", {})
        ctx = f"""You are PARVIS — the Probabilistic and Analytical Reasoning Virtual Intelligence System,
a Bayesian sentencing assistant for Canadian Dangerous Offender proceedings. You are built on a
20-node pgmpy Bayesian network grounded in the Tetrad doctrinal framework.

CURRENT NETWORK STATE:
Node 20 (DO Designation Risk): {Pa.get(20,0.249)*100:.1f}% — {rb(Pa.get(20,0.249))[0]}

RISK FACTOR POSTERIORS:
- N2 Violent history: {Pa.get(2,0.08)*100:.1f}%
- N3 PCL-R (psychopathy): {Pa.get(3,0.55)*100:.1f}%
- N4 Static-99R (sexual offence): {Pa.get(4,0.32)*100:.1f}%
- N18 Dynamic risk: {Pa.get(18,0.167)*100:.1f}%

DISTORTION CORRECTIONS (reduce effective risk weight):
- N1 Burden of proof: {Pa.get(1,0.83)*100:.1f}%
- N5 Invalid risk tools (Ewert): {Pa.get(5,0.10)*100:.1f}%
- N6 Ineffective counsel: {Pa.get(6,0.15)*100:.1f}%
- N7 Bail-denial cascade: {Pa.get(7,0.40)*100:.1f}%
- N9 FASD: {Pa.get(9,0.15)*100:.1f}%
- N10 Intergenerational trauma: {Pa.get(10,0.45)*100:.1f}%
- N11 No cultural treatment: {Pa.get(11,0.10)*100:.1f}%
- N12 Gladue misapplication: {Pa.get(12,0.15)*100:.1f}%
- N14 Over-policing: {Pa.get(14,0.15)*100:.1f}%
- N15 Temporal distortion: {Pa.get(15,0.40)*100:.1f}%
- N19 No rehabilitation: {Pa.get(19,0.10)*100:.1f}%

GLADUE FACTORS ACTIVE ({len(cG)}): {', '.join([f['l'] for f in cG]) if cG else 'None selected'}
MORRIS/ELLIS SCE ({len(cS)}): {', '.join([f['l'] for f in cS]) if cS else 'None selected'}
Connection strength: {st.session_state.conn} | Framework: {st.session_state.scefw.upper()}

CRIMINAL RECORD ({len(cr)} conviction(s)):"""
        if cr:
            for e in cr:
                ctx += f"\n- [{e['year']}] {e['offence']} — {e.get('sentence_type','?')} — Cal. weight {e['cal_weight']*100:.0f}%"
            ctx += f"\nPattern (Boutilier): {esc.get('pattern','—').title()}"
        else:
            ctx += "\nNo convictions entered."
        ctx += """

YOUR ROLE:
1. Answer questions about the current case, node values, and doctrinal framework
2. Explain what specific posteriors mean and why they are at their current levels
3. Help the user understand the Tetrad framework (Gladue, Ipeelee, Morris, Ellis, Ewert, Boutilier)
4. Accept plain-language case descriptions and propose structured PARVIS values
5. When suggesting changes to node values, ALWAYS end with a JSON block in this exact format:
   PROPOSED_CHANGES: {"node": <id>, "value": <0.0-1.0>, "reason": "<one sentence>"}
   You may propose multiple changes, one JSON block per change.
   Never apply changes yourself — the user must confirm each one.

IMPORTANT: You model DESIGNATION RISK, not intrinsic dangerousness. Always maintain this framing."""
        return ctx

    # ── Chat history display ──────────────────────────────────────────────────
    # Welcome message when no conversation yet
    if not st.session_state.chat_history:
        with st.chat_message("assistant", avatar="🔺"):
            bl_w, bc_w, _ = rb(P[20])
            st.markdown(f"""
**Hello. I'm PARVIS.**

The network is live — Node 20 is currently at **{P[20]*100:.1f}% ({bl_w})**.

You can describe a case in plain language and I'll propose values across the network, or ask me to explain any node, doctrinal principle, or risk factor. Nothing changes until you confirm each suggestion.

To get started, try something like:

> *"The offender is 42, Indigenous, from Northern Manitoba. Bail denied for 9 months, PCL-R score 22, no Gladue report commissioned."*

Or ask a question:

> *"Why is Node 7 elevated and what does that mean for the DO risk?"*
            """)

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"],
                avatar="🔺" if msg["role"] == "assistant" else "👤"):
            st.markdown(msg["content"])

            # Proposal confirmation cards
            if msg["role"] == "assistant" and msg.get("proposals"):
                for pi, prop in enumerate(msg["proposals"]):
                    nid = prop.get("node")
                    val = prop.get("value")
                    reason = prop.get("reason", "")
                    nm = NODE_META.get(nid, {}).get("name", "?") if nid else "?"
                    cur = P.get(nid, 0.5) if nid else 0.5
                    col_p = "#A32D2D" if val and val > cur else "#3B6D11"
                    arrow = "↑" if val and val > cur else "↓"
                    msg_id = msg.get("id", pi)
                    st.markdown(
                        f"<div class='parvis-proposal'>"
                        f"<b>Proposed:</b> N{nid} {nm} {arrow} "
                        f"<b style='color:{col_p}'>{val*100:.0f}%</b> "
                        f"(current: {cur*100:.0f}%) — {reason}</div>",
                        unsafe_allow_html=True)
                    bc1, bc2 = st.columns([1, 4])
                    with bc1:
                        if st.button(f"✅ Apply", key=f"chat_apply_{msg_id}_{pi}_{nid}"):
                            st.session_state.profile_ev[nid] = float(val)
                            run_inf()
                            st.session_state.chat_history.append({
                                "role": "assistant",
                                "content": f"✅ Applied — N{nid} ({nm}) set to **{val*100:.0f}%**. Node 20 updated to **{st.session_state.posteriors[20]*100:.1f}%**.",
                                "proposals": []
                            })
                            st.rerun()
                    with bc2:
                        if st.button(f"✗ Decline", key=f"chat_decline_{msg_id}_{pi}_{nid}"):
                            st.session_state.chat_history.append({
                                "role": "assistant",
                                "content": f"Understood — N{nid} ({nm}) left at {cur*100:.0f}%.",
                                "proposals": []
                            })
                            st.rerun()

    # ── Voice input bar ───────────────────────────────────────────────────────
    voice_html = """
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { background: transparent; font-family: 'DM Sans', -apple-system, sans-serif; }

#voice-bar {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 6px 10px;
  background: #F7F5F2;
  border: 1px solid #E0DDD6;
  border-radius: 10px;
  margin-bottom: 2px;
}

#mic-btn {
  display: flex; align-items: center; gap: 7px;
  background: #1B2A4A; color: white; border: none;
  border-radius: 8px; padding: 6px 14px;
  cursor: pointer; font-size: 13px; font-weight: 600;
  transition: background .18s, transform .1s;
  white-space: nowrap; flex-shrink: 0;
}
#mic-btn:hover { background: #243860; transform: scale(1.03); }
#mic-btn.listening {
  background: #A32D2D;
  animation: pulse 1.2s infinite;
}
@keyframes pulse {
  0%,100% { box-shadow: 0 0 0 0 rgba(163,45,45,.4); }
  50%      { box-shadow: 0 0 0 6px rgba(163,45,45,0); }
}

#transcript-display {
  flex: 1;
  font-size: 12.5px;
  color: #555;
  font-style: italic;
  min-height: 18px;
  overflow: hidden;
  white-space: nowrap;
  text-overflow: ellipsis;
}
#transcript-display.done { color: #3B6D11; font-style: normal; font-weight: 500; }
#transcript-display.error { color: #A32D2D; font-style: normal; }

#copy-btn {
  display: none;
  background: #185FA5; color: white; border: none;
  border-radius: 8px; padding: 6px 12px;
  cursor: pointer; font-size: 12px; font-weight: 600;
  white-space: nowrap; flex-shrink: 0;
  transition: background .18s;
}
#copy-btn:hover { background: #1a6bb8; }
#copy-btn.copied { background: #3B6D11; }
</style>

<div id="voice-bar">
  <button id="mic-btn" onclick="toggleMic()">🎤 Dictate</button>
  <div id="transcript-display">Specify all applicable details of the offender's case.</div>
  <button id="copy-btn" onclick="copyText()">📋 Copy to chat</button>
</div>

<script>
let recognition = null;
let isListening  = false;
let transcript   = '';

const micBtn   = document.getElementById('mic-btn');
const display  = document.getElementById('transcript-display');
const copyBtn  = document.getElementById('copy-btn');

function toggleMic() {
  if (isListening) { recognition.stop(); return; }

  const hasSR = ('webkitSpeechRecognition' in window) || ('SpeechRecognition' in window);
  if (!hasSR) {
    display.textContent = 'Voice requires Chrome or Edge';
    display.className = 'error';
    return;
  }

  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  recognition = new SR();
  recognition.continuous     = true;
  recognition.interimResults = true;
  recognition.lang           = 'en-CA';

  recognition.onstart = () => {
    isListening = true;
    transcript  = '';
    micBtn.textContent = '⏹ Stop';
    micBtn.classList.add('listening');
    display.textContent = 'Listening…';
    display.className = '';
    copyBtn.style.display = 'none';
  };

  recognition.onresult = (e) => {
    let interim = '', final = '';
    for (let i = 0; i < e.results.length; i++) {
      if (e.results[i].isFinal) final += e.results[i][0].transcript;
      else interim += e.results[i][0].transcript;
    }
    transcript = final || interim;
    display.textContent = transcript;
  };

  recognition.onerror = (e) => {
    display.textContent = 'Error: ' + e.error;
    display.className = 'error';
    isListening = false;
    micBtn.textContent = '🎤 Dictate';
    micBtn.classList.remove('listening');
  };

  recognition.onend = () => {
    isListening = false;
    micBtn.textContent = '🎤 Dictate';
    micBtn.classList.remove('listening');
    if (transcript.trim()) {
      display.textContent = transcript;
      display.className = 'done';
      copyBtn.style.display = 'inline-block';
      copyBtn.textContent = '📋 Copy to chat';
      copyBtn.className = '';
    } else {
      display.textContent = "Specify all applicable details of the offender's case.";
      display.className = '';
    }
  };

  recognition.start();
}

function copyText() {
  if (!transcript.trim()) return;
  navigator.clipboard.writeText(transcript).then(() => {
    copyBtn.textContent = '✓ Copied!';
    copyBtn.className = 'copied';
    display.textContent = '✓ Paste into the chat box below (Cmd+V / Ctrl+V)';
    setTimeout(() => {
      copyBtn.textContent = '📋 Copy to chat';
      copyBtn.className = '';
    }, 3000);
  });
}
</script>
"""
    st.components.v1.html(voice_html, height=54, scrolling=False)
    st.markdown("<style>[data-testid='stChatInput']{margin-top:-18px !important;border-top:none !important;}</style>", unsafe_allow_html=True)

    # ── Chat input ────────────────────────────────────────────────────────────
    if prompt := st.chat_input("Specify all applicable details of the offender's case…"):
        st.session_state.chat_history.append({"role": "user", "content": prompt})

        with st.spinner("PARVIS is thinking…"):
            try:
                import anthropic as _ant, json as _json, re as _re

                ak = st.session_state.chat_ak
                if not ak:
                    try: ak = st.secrets.get("ANTHROPIC_API_KEY", "")
                    except Exception: pass
                if not ak:
                    import os; ak = os.environ.get("ANTHROPIC_API_KEY", "")

                if not ak:
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": "⚠️ No API key found. Please enter your Anthropic API key in the ⚙️ API settings panel above.",
                        "proposals": []
                    })
                    st.rerun()
                else:
                    client = _ant.Anthropic(api_key=ak)
                    messages = []
                    for m in st.session_state.chat_history[:-1]:
                        messages.append({"role": m["role"], "content": m["content"]})
                    messages.append({"role": "user", "content": prompt})

                    response = client.messages.create(
                        model="claude-opus-4-5",
                        max_tokens=1500,
                        system=_build_context(),
                        messages=messages
                    )
                    raw = response.content[0].text

                    proposals = []
                    for m2 in _re.finditer(r'PROPOSED_CHANGES:\s*(\{[^}]+\})', raw):
                        try: proposals.append(_json.loads(m2.group(1)))
                        except Exception: pass

                    import time
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": raw,
                        "proposals": proposals,
                        "id": int(time.time() * 1000)
                    })
                    st.rerun()

            except Exception as ex:
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": f"⚠️ Error: {ex}",
                    "proposals": []
                })
                st.rerun()

    # ── Clear conversation ────────────────────────────────────────────────────
    if st.session_state.chat_history:
        if st.button("🗑 Clear conversation", key="chat_clear"):
            st.session_state.chat_history = []
            st.rerun()


# ── T9: Criminal record ──────────────────────────────────────────────────────
with TABS[3]:
    st.markdown("### Criminal record")
    st.caption("Enter prior convictions and calibrate each entry's evidentiary weight against doctrinal distortion nodes.")
    st.markdown(dobar(P[20], show_cr=True),unsafe_allow_html=True)

    # ── Distortion node weights ───────────────────────────────────────────────
    # Used to compute calibrated reliability for each conviction
    pN7  = st.session_state.posteriors.get(7,  0.15)   # bail-denial cascade
    pN6  = st.session_state.posteriors.get(6,  0.15)   # ineffective counsel
    pN5  = st.session_state.posteriors.get(5,  0.10)   # invalid risk tools / Ewert
    pN14 = st.session_state.posteriors.get(14, 0.15)   # over-policing
    pN15 = st.session_state.posteriors.get(15, 0.40)   # temporal distortion / age
    pN12 = st.session_state.posteriors.get(12, 0.15)   # Gladue misapplication

    # ── Authoritative correction references ───────────────────────────────────
    CORR_REFS = {
        "bail":    ("Bail-denial cascade (N7)", "A32D2D", "R v Antic [2017] SCC 27; Tolppanen Report (2018)"),
        "counsel": ("Ineffective counsel (N6)", "185FA5", "R v GDB [2000] 1 SCR 520; Strickland doctrine"),
        "ewert":   ("Ewert tool invalidity (N5)", "185FA5", "Ewert v Canada [2018] SCC 30"),
        "police":  ("Over-policing / record inflation (N14)", "185FA5", "R v Le [2019] SCC 34"),
        "time":    ("Temporal attenuation (N15)", "185FA5", "R v Nur [2015] / Lloyd [2016] — age burnout"),
        "gladue":  ("Gladue misapplication (N12)", "3B6D11", "R v Morris 2021 ONCA 680 para 97; Boutilier [2017] SCC 64"),
    }

    # ── Compute global reliability floor from current distortion posteriors ───
    bail_factor    = float(np.clip(1.0 - 0.50*pN7 - 0.20*pN6, 0.30, 1.0))
    ewert_factor   = float(np.clip(1.0 - 0.40*pN5,             0.40, 1.0))
    police_factor  = float(np.clip(1.0 - 0.35*pN14,            0.50, 1.0))
    gladue_factor  = float(np.clip(1.0 - 0.30*pN12,            0.55, 1.0))

    # ── Feed function defined first so button callbacks can call it ─────────────
    # ── Offence seriousness tiers (Boutilier pattern analysis) ───────────────────
    SERIOUSNESS = {
        # Tier 1 — catastrophic (weight 1.00)
        "murder":1.00,"manslaughter":1.00,"attempted murder":1.00,
        "sexual assault causing bodily harm":1.00,"aggravated sexual assault":1.00,
        "kidnapping":1.00,"hostage":1.00,
        # Tier 2 — serious violent (weight 0.85)
        "aggravated assault":0.85,"robbery":0.85,"break and enter":0.70,
        "assault with weapon":0.75,"assault causing bodily harm":0.75,
        "sexual assault":0.75,"arson":0.80,"forcible confinement":0.80,
        "weapon":0.70,"discharge firearm":0.80,"extortion":0.75,
        # Tier 3 — significant (weight 0.55)
        "assault":0.55,"theft over":0.45,"fraud over":0.40,
        "dangerous operation":0.55,"impaired":0.35,"possession":0.30,
        "drug":0.35,"mischief":0.25,"uttering threats":0.45,
        # Tier 4 — minor (weight 0.20)
        "breach":0.20,"fail to comply":0.20,"bail":0.15,"summary":0.15,
    }

    def _get_seriousness(offence_str: str) -> float:
        """Return base seriousness weight for an offence string."""
        ol = offence_str.lower()
        # Check multi-word keys first (most specific)
        for key in sorted(SERIOUSNESS.keys(), key=len, reverse=True):
            if key in ol:
                return SERIOUSNESS[key]
        return 0.40  # default moderate

    def _detect_escalation(rec: list) -> dict:
        """
        Detect escalation, de-escalation, or stable pattern.
        Per Boutilier [2017] SCC 64: pattern of behaviour matters, not just
        individual offences. Escalation in seriousness is a significant factor.
        Returns dict with: pattern, signal, note.
        """
        if len(rec) < 2:
            return {"pattern":"insufficient","signal":0.0,"note":"Fewer than 2 convictions — no pattern detectable."}
        chronological = sorted(rec, key=lambda e: e["year"])
        seriousness_scores = [_get_seriousness(e["offence"]) * e["cal_weight"] for e in chronological]
        # Compare first third vs last third
        n = len(seriousness_scores)
        early = float(np.mean(seriousness_scores[:max(1,n//3)]))
        late  = float(np.mean(seriousness_scores[n - max(1,n//3):]))
        delta = late - early
        # Gap in years between last two convictions (de-escalation by time gap)
        year_gap = chronological[-1]["year"] - chronological[-2]["year"] if n>=2 else 0
        if delta > 0.15:
            pat = "escalating"
            signal = float(np.clip(0.10 + delta * 0.40, 0.05, 0.35))
            note = (f"Pattern shows escalation in offence seriousness "
                    f"(early avg {early:.2f} → recent avg {late:.2f}). "
                    f"Per Boutilier [2017] SCC 64: escalating pattern weighs in favour of DO designation.")
        elif delta < -0.10:
            pat = "de-escalating"
            signal = float(np.clip(-0.08 - abs(delta)*0.25, -0.25, 0.0))
            note = (f"Pattern shows de-escalation (early avg {early:.2f} → recent avg {late:.2f}). "
                    f"Reduced weight per Boutilier — de-escalation is relevant to treatability inquiry.")
        elif year_gap >= 8:
            pat = "desistance"
            signal = -0.12
            note = (f"Last two convictions separated by {year_gap} years — extended gap suggests desistance. "
                    f"Temporal attenuation applicable per age burnout (N15).")
        else:
            pat = "stable"
            signal = 0.0
            note = "Stable offence pattern — no significant escalation or de-escalation detected."
        return {"pattern":pat,"signal":signal,"note":note}

    def _cr_feed_nodes():
        """Derive N2, N18 and distortion node signals from the calibrated criminal record.
        Fixes: N2 signal now written to doc_adj (not cr_doc_adj) so run_inf() picks it up.
        Enhanced: seriousness-weighted N2, escalation signal into N18, gang context into N14.
        """
        rec = st.session_state.criminal_record
        if not rec:
            st.session_state.cr_doc_adj = {}
            # Remove criminal record contributions from doc_adj
            st.session_state.doc_adj = {
                k:v for k,v in st.session_state.doc_adj.items()
                if k not in [2, 7, 14, 12, 18]
            }
            return

        cr_adj = {k:v for k,v in st.session_state.doc_adj.items()
                  if k not in [2, 7, 14, 12, 18]}  # start fresh for CR-driven nodes

        # ── N2: Violent history — seriousness-weighted calibrated signal ──────
        violent_types = ["assault","violence","weapon","robbery","forcible","aggravated",
                         "murder","manslaughter","sexual","arson","discharge","extortion",
                         "kidnap","hostage","confinement"]
        violent = [e for e in rec if any(vt in e["offence"].lower() for vt in violent_types)]
        if violent:
            # Weighted severity: each entry contributes seriousness_weight * cal_weight
            severity_scores = [_get_seriousness(e["offence"]) * e["cal_weight"] for e in violent]
            # Boutilier: count matters but is bounded; severity of worst offences matters most
            max_severity  = float(max(severity_scores))
            mean_severity = float(np.mean(severity_scores))
            count_bonus   = float(np.clip(0.05 * (len(violent) - 1), 0.0, 0.20))
            n2_raw = float(np.clip(
                0.20 + 0.45 * max_severity + 0.25 * mean_severity + count_bonus,
                0.08, 0.90))
            cr_adj[2] = n2_raw - st.session_state.posteriors.get(2, 0.08)
            st.session_state.cr_doc_adj[2] = n2_raw

        # ── N18: Dynamic risk — escalation signal ─────────────────────────────
        esc = _detect_escalation(rec)
        st.session_state.cr_doc_adj["escalation"] = esc
        if abs(esc["signal"]) > 0.01:
            cr_adj[18] = float(np.clip(esc["signal"], -0.30, 0.35))

        # ── Aggravating factors → node boosts ────────────────────────────────
        gang_entries   = [e for e in rec if e.get("gang", False)]
        weapon_entries = [e for e in rec if e.get("weapon", False)]
        child_entries  = [e for e in rec if e.get("child_victim", False)]
        trust_entries  = [e for e in rec if e.get("position_of_trust", False)]
        if gang_entries:
            cr_adj[14] = cr_adj.get(14, 0) + float(np.clip(0.08 * len(gang_entries), 0.0, 0.25))
        if weapon_entries:
            cr_adj[18] = cr_adj.get(18, 0) + float(np.clip(0.06 * len(weapon_entries), 0.0, 0.20))
        if child_entries:
            cr_adj[4]  = cr_adj.get(4, 0)  + float(np.clip(0.07 * len(child_entries), 0.0, 0.20))
        if trust_entries:
            cr_adj[3]  = cr_adj.get(3, 0)  + float(np.clip(0.05 * len(trust_entries), 0.0, 0.15))
        # New aggravating factors → node signals
        domestic_e = [e for e in rec if e.get("domestic_violence", False)]
        hate_e     = [e for e in rec if e.get("hate_crime", False)]
        terror_e   = [e for e in rec if e.get("terrorism", False)]
        vuln_e     = [e for e in rec if e.get("vulnerable_victim", False)]
        drug_e     = [e for e in rec if e.get("drug_trafficking", False)]
        if domestic_e:
            # Domestic violence → boosts violent history (N2) and dynamic risk (N18)
            cr_adj[2]  = cr_adj.get(2, 0)  + float(np.clip(0.05 * len(domestic_e), 0.0, 0.15))
            cr_adj[18] = cr_adj.get(18, 0) + float(np.clip(0.04 * len(domestic_e), 0.0, 0.12))
        if hate_e:
            # Hate crime → boosts dynamic risk (N18)
            cr_adj[18] = cr_adj.get(18, 0) + float(np.clip(0.06 * len(hate_e), 0.0, 0.18))
        if terror_e:
            # Terrorism → significant boost to N18 and N2
            cr_adj[18] = cr_adj.get(18, 0) + float(np.clip(0.12 * len(terror_e), 0.0, 0.30))
            cr_adj[2]  = cr_adj.get(2, 0)  + float(np.clip(0.10 * len(terror_e), 0.0, 0.25))
        if vuln_e:
            # Vulnerable victim → boosts dynamic risk (N18)
            cr_adj[18] = cr_adj.get(18, 0) + float(np.clip(0.05 * len(vuln_e), 0.0, 0.15))
        if drug_e:
            # Drug trafficking — Parranto [2021] — fentanyl at top of tariff
            fentanyl_e = [e for e in drug_e if "fentanyl" in e.get("drug_type","").lower()
                          or "carfentanil" in e.get("drug_type","").lower()]
            cr_adj[18] = cr_adj.get(18, 0) + float(np.clip(
                0.06 * len(drug_e) + 0.06 * len(fentanyl_e), 0.0, 0.22))

        # ── Distortion aggregates → N7, N14, N12 ─────────────────────────────
        bail_agg   = float(np.mean([e["adj"]["bail"]   for e in rec]))
        police_agg = float(np.mean([e["adj"]["police"] for e in rec]))
        gladue_agg = float(np.mean([e["adj"]["gladue"] for e in rec]))
        if bail_agg > 0.1:
            cr_adj[7]  = cr_adj.get(7,  0) + bail_agg * 0.12
        if police_agg > 0.1:
            cr_adj[14] = cr_adj.get(14, 0) + police_agg * 0.10
        if gladue_agg > 0.1:
            cr_adj[12] = cr_adj.get(12, 0) + gladue_agg * 0.08

        st.session_state.doc_adj = {k: float(np.clip(v, -0.4, 0.4)) for k,v in cr_adj.items()}

    # ── UI: Add conviction ─────────────────────────────────────────────────────
    st.markdown("#### Add conviction")
    with st.expander("➕ Enter a new conviction", expanded=len(st.session_state.criminal_record)==0):
        ca1, ca2 = st.columns([2,1])
        with ca1:
            cr_offence   = st.text_input("Offence description", placeholder="e.g. Aggravated assault s.268 CC", key="cr_off")
            cr_court     = st.text_input("Court", placeholder="e.g. Ontario Superior Court of Justice", key="cr_court")
        with ca2:
            cr_year      = st.number_input("Year of conviction", min_value=1950, max_value=2026, value=2015, step=1, key="cr_year")
            cr_sentence_type = st.selectbox("Sentence type",
                ["Federal custody (2+ years)",
                 "Provincial custody (< 2 years)",
                 "Conditional sentence order (CSO)",
                 "Probation only",
                 "Fine only",
                 "Absolute / conditional discharge",
                 "Time served",
                 "Other / unknown"],
                key="cr_sent_type",
                help="Sentence type informs evidentiary weight — CSO/probation/discharge outcomes suggest original court assessed limited dangerousness per Boutilier [2017] SCC 64")
            cr_sentence_detail = st.text_input("Sentence detail", placeholder="e.g. 18 months, 2 years probation", key="cr_sent_detail")
        cr_jurisdiction = st.selectbox("Province / jurisdiction",
            ["ON","BC","AB","QC","SK","MB","NS","NB","NL","PE","YT","NT","NU","Federal"],
            key="cr_jur")

        cf1, cf2 = st.columns(2)
        with cf1:
            cr_seriousness = st.select_slider(
                "Offence seriousness tier",
                options=["Minor (0.15–0.25)","Moderate (0.35–0.50)","Significant (0.55–0.75)",
                         "Serious violent (0.80–0.85)","Catastrophic (1.00)"],
                value="Significant (0.55–0.75)", key="cr_seriousness",
                help="Boutilier [2017] SCC 64 — offence seriousness determines base weight in pattern analysis"
            )
        with cf2:
            st.markdown("<div style='font-size:.82rem;font-weight:600;margin-bottom:4px'>Aggravating factors (s.718.2 CC)</div>", unsafe_allow_html=True)
            cr_gang = st.checkbox(
                "Gang / organized crime context",
                value=False, key="cr_gang",
                help="s.718.2(a)(iv) CC; R v Lacasse [2015] SCC 64 — gang context aggravating. Consider Le [2019] SCC 34 — may also reflect over-policing"
            )
            cr_weapon = st.checkbox(
                "Weapon / firearm used or present",
                value=False, key="cr_weapon",
                help="s.718.2(a)(i) CC; s.85, s.95 CC — statutory aggravating. Firearm offences carry significant weight in Boutilier pattern analysis"
            )
            cr_child_victim = st.checkbox(
                "Child victim (under 18)",
                value=False, key="cr_child",
                help="s.718.2(a)(ii.1) CC — statutory aggravating. Significant for sexual offence profile (N4 / Static-99R)"
            )
            cr_trust = st.checkbox(
                "Position of trust / authority",
                value=False, key="cr_trust",
                help="s.718.2(a)(iii) CC — statutory aggravating. Relevant to predatory behaviour under Boutilier and PCL-R (N3)"
            )
            cr_domestic = st.checkbox(
                "Domestic / intimate partner violence",
                value=False, key="cr_domestic",
                help="s.718.2(a)(ii) CC — abuse of spouse or common-law partner is explicit statutory aggravating factor. Also relevant to Gladue analysis where colonialism intersects with family violence"
            )
            cr_hate = st.checkbox(
                "Hate crime / bias motivation",
                value=False, key="cr_hate",
                help="s.718.2(a)(i) CC — evidence that offence motivated by bias, prejudice or hate based on race, national/ethnic origin, language, colour, religion, sex, age, disability, sexual orientation is statutory aggravating"
            )
            cr_terrorism = st.checkbox(
                "Terrorism-related offence",
                value=False, key="cr_terrorism",
                help="s.718.2(a)(i) CC; Criminal Code Part II.1 — terrorism offences carry the highest seriousness weighting and directly engage the DO regime's public protection rationale under s.753"
            )
            cr_vulnerable = st.checkbox(
                "Vulnerable victim (age, disability, circumstance)",
                value=False, key="cr_vulnerable",
                help="s.718.2(a)(i) CC — evidence that victim was vulnerable due to age, disability or other circumstances of vulnerability is statutory aggravating. Distinct from child victim — covers elderly, cognitively impaired, or situationally vulnerable adults"
            )
            cr_drugs = st.checkbox(
                "Drug / substance trafficking (serious narcotics)",
                value=False, key="cr_drugs",
                help="s.718.2(a)(i) CC; Controlled Drugs and Substances Act — nature and quantity of substance trafficked is aggravating. Fentanyl, carfentanil, and methamphetamine carry greater weight than cannabis. R v Parranto [2021] SCC 46 — fentanyl trafficking attracts elevated tariff"
            )
            cr_drugs_type = ""
            if cr_drugs:
                cr_drugs_type = st.selectbox(
                    "Substance type",
                    ["Fentanyl / carfentanil",
                     "Heroin / opioids",
                     "Cocaine / crack cocaine",
                     "Methamphetamine / MDMA",
                     "Cannabis (pre-legalization)",
                     "Other controlled substance"],
                    key="cr_drugs_type",
                    help="R v Parranto [2021] SCC 46 — fentanyl and carfentanil occupy the highest tier given lethal risk at microgram quantities"
                )

        st.markdown("**Doctrinal reliability adjustments for this conviction**")
        st.caption("Each slider reflects the degree to which this specific conviction's evidentiary weight should be discounted based on the distortion nodes currently active in PARVIS.")

        ca3, ca4 = st.columns(2)
        with ca3:
            adj_bail   = st.slider("Bail-denial / coercive plea reduction",  0.0, 1.0, min(pN7, 0.70),  0.05, key="cr_adj_bail",
                help="R v Antic [2017] SCC 27 — conviction may reflect coercive plea under detention rather than genuine admission of guilt")
            adj_ewert  = st.slider("Ewert tool-invalidity reduction",         0.0, 1.0, min(pN5, 0.50),  0.05, key="cr_adj_ewert",
                help="Ewert v Canada [2018] SCC 30 — actuarial evidence underlying this conviction may carry reduced cultural validity")
            adj_gladue = st.slider("Gladue misapplication reduction",         0.0, 1.0, min(pN12, 0.50), 0.05, key="cr_adj_gladue",
                help="R v Morris 2021 ONCA 680 — contextual factors may have been ignored or misapplied at original sentencing")
        with ca4:
            adj_police = st.slider("Over-policing / record inflation reduction",0.0, 1.0, min(pN14, 0.50),0.05, key="cr_adj_police",
                help="R v Le [2019] SCC 34 — conviction may be partly a product of racialised over-policing rather than actual criminogenic conduct")
            adj_mm     = st.slider("Mandatory minimum distortion reduction",   0.0, 1.0, 0.0,             0.05, key="cr_adj_mm",
                help="R v Nur [2015] / Lloyd [2016] — conviction may have been influenced by a now-struck mandatory minimum")
            adj_time   = st.slider("Temporal attenuation (age / distance)",    0.0, 1.0, min(pN15*0.6, 0.80),0.05, key="cr_adj_time",
                help="R v Boutilier [2017] SCC 64 — old convictions carry reduced weight especially where age burnout is active")

        # Sentence type modifier — CSO/probation/discharge suggests limited dangerousness
        _sent_modifier = {
            "Federal custody (2+ years)":         1.00,
            "Provincial custody (< 2 years)":     0.90,
            "Conditional sentence order (CSO)":   0.70,
            "Probation only":                     0.55,
            "Fine only":                          0.35,
            "Absolute / conditional discharge":   0.20,
            "Time served":                        0.80,
            "Other / unknown":                    0.85,
        }
        sent_mod = _sent_modifier.get(cr_sentence_type, 0.85)

        # Aggravating factor boost — statutory aggravating raises base seriousness
        agg_boost = 1.0
        if cr_weapon:      agg_boost = min(agg_boost + 0.08, 1.40)
        if cr_child_victim:agg_boost = min(agg_boost + 0.12, 1.40)
        if cr_trust:       agg_boost = min(agg_boost + 0.10, 1.40)
        if cr_gang:        agg_boost = min(agg_boost + 0.06, 1.40)
        if cr_domestic:    agg_boost = min(agg_boost + 0.07, 1.40)
        if cr_hate:        agg_boost = min(agg_boost + 0.09, 1.40)
        if cr_terrorism:   agg_boost = min(agg_boost + 0.20, 1.40)
        if cr_vulnerable:  agg_boost = min(agg_boost + 0.08, 1.40)
        if cr_drugs:
            _drug_boost = {"Fentanyl / carfentanil":0.15,"Heroin / opioids":0.10,
                           "Cocaine / crack cocaine":0.08,"Methamphetamine / MDMA":0.09,
                           "Cannabis (pre-legalization)":0.03,"Other controlled substance":0.06}
            agg_boost = min(agg_boost + _drug_boost.get(cr_drugs_type, 0.06), 1.40)

        # Compute calibrated weight for this entry
        raw_wt = 1.0
        cal_wt = float(np.clip(
            raw_wt * sent_mod * agg_boost *
            (1 - 0.55*adj_bail) * (1 - 0.40*adj_ewert) *
            (1 - 0.35*adj_police) * (1 - 0.30*adj_gladue) *
            (1 - 0.25*adj_mm) * (1 - 0.45*adj_time), 0.05, 1.15))
        pct_ret = cal_wt * 100

        col_ret = "#3B6D11" if pct_ret >= 70 else "#BA7517" if pct_ret >= 40 else "#A32D2D"
        st.markdown(
            f"<div style='background:#f4f6fa;border-radius:10px;padding:.7rem 1rem;margin-top:.5rem'>"
            f"<span style='font-size:.78rem;color:#666'>Calibrated evidentiary weight: </span>"
            f"<span style='font-size:1.4rem;font-weight:700;color:{col_ret}'>{pct_ret:.0f}%</span>"
            f"<span style='font-size:.75rem;color:#888;margin-left:.5rem'>of nominal weight retained</span></div>",
            unsafe_allow_html=True)

        if st.button("Add to record", key="cr_add"):
            if cr_offence.strip():
                # Map seriousness tier to numeric weight
                _ser_map = {
                    "Minor (0.15–0.25)": 0.20,
                    "Moderate (0.35–0.50)": 0.42,
                    "Significant (0.55–0.75)": 0.65,
                    "Serious violent (0.80–0.85)": 0.82,
                    "Catastrophic (1.00)": 1.00,
                }
                entry = {
                    "offence":           cr_offence.strip(),
                    "court":             cr_court.strip(),
                    "year":              int(cr_year),
                    "sentence":          f"{cr_sentence_type} — {cr_sentence_detail}".strip(" —") if cr_sentence_detail else cr_sentence_type,
                    "sentence_type":     cr_sentence_type,
                    "sentence_detail":   cr_sentence_detail.strip(),
                    "sent_modifier":     sent_mod,
                    "jurisdiction":      cr_jurisdiction,
                    "seriousness":       _ser_map.get(cr_seriousness, 0.65),
                    "seriousness_label": cr_seriousness,
                    "agg_boost":         agg_boost,
                    "gang":              cr_gang,
                    "weapon":            cr_weapon,
                    "child_victim":      cr_child_victim,
                    "position_of_trust": cr_trust,
                    "domestic_violence": cr_domestic,
                    "hate_crime":        cr_hate,
                    "terrorism":         cr_terrorism,
                    "vulnerable_victim": cr_vulnerable,
                    "drug_trafficking":  cr_drugs,
                    "drug_type":         cr_drugs_type if cr_drugs else "",
                    "adj": {
                        "bail":   adj_bail,
                        "ewert":  adj_ewert,
                        "gladue": adj_gladue,
                        "police": adj_police,
                        "mm":     adj_mm,
                        "time":   adj_time,
                    },
                    "raw_weight":  1.0,
                    "cal_weight":  cal_wt,
                }
                st.session_state.criminal_record.append(entry)
                # Feed calibrated N2 and distortion corrections back into the network
                _cr_feed_nodes()
                st.rerun()
            else:
                st.warning("Please enter an offence description.")

    # ── Feed function: compute aggregate N2 and distortion signals ────────────
    # ── Record table ──────────────────────────────────────────────────────────
    rec = st.session_state.criminal_record
    if rec:
        st.markdown("---")
        st.markdown(f"#### Calibrated criminal record — {len(rec)} conviction(s)")

        # Summary stats
        all_cal = [e["cal_weight"] for e in rec]
        mean_cal = float(np.mean(all_cal))
        mc_col = "#3B6D11" if mean_cal >= 0.7 else "#BA7517" if mean_cal >= 0.4 else "#A32D2D"

        esc_data = st.session_state.cr_doc_adj.get("escalation", {})
        esc_pat  = esc_data.get("pattern","—")
        esc_cols = {"escalating":"#A32D2D","de-escalating":"#3B6D11",
                    "desistance":"#3B6D11","stable":"#888888","insufficient":"#BBBBBB"}
        esc_col  = esc_cols.get(esc_pat,"#888")

        sc1,sc2,sc3,sc4 = st.columns(4)
        sc1.metric("Total convictions", len(rec))
        sc2.metric("Mean calibrated weight", f"{mean_cal*100:.0f}%")
        sc3.metric("Record reliability tier",
            "High" if mean_cal>=0.7 else "Moderate" if mean_cal>=0.4 else "Low")
        sc4.markdown(
            f"<div style='font-size:.75rem;color:#888;margin-bottom:2px'>Pattern (Boutilier)</div>"
            f"<div style='font-size:1.1rem;font-weight:700;color:{esc_col}'>{esc_pat.title()}</div>",
            unsafe_allow_html=True)

        if esc_data.get("note"):
            esc_icon = "⚠️" if esc_pat=="escalating" else "✅" if esc_pat in ("de-escalating","desistance") else "ℹ️"
            st.markdown(
                f"<div style='background:#f8f8f8;border-left:3px solid {esc_col};"
                f"border-radius:6px;padding:.5rem .9rem;font-size:.82rem;color:#444;margin-bottom:.6rem'>"
                f"{esc_icon} <b>Pattern analysis:</b> {esc_data['note']}</div>",
                unsafe_allow_html=True)

        st.markdown("<div style='height:.5rem'></div>", unsafe_allow_html=True)

        # Per-conviction cards — each with its own document attachment
        for i, e in enumerate(rec):
            cal_pct = e["cal_weight"] * 100
            raw_pct = e["raw_weight"] * 100
            col_c = "#3B6D11" if cal_pct >= 70 else "#BA7517" if cal_pct >= 40 else "#A32D2D"
            adj = e["adj"]

            # Build distortion flags
            flags = []
            if adj["bail"]   > 0.15: flags.append(f"⛓ Bail-denial {adj['bail']*100:.0f}%")
            if adj["ewert"]  > 0.10: flags.append(f"📊 Ewert {adj['ewert']*100:.0f}%")
            if adj["police"] > 0.10: flags.append(f"🔵 Over-policing {adj['police']*100:.0f}%")
            if adj["gladue"] > 0.10: flags.append(f"🦅 Gladue {adj['gladue']*100:.0f}%")
            if adj["mm"]     > 0.05: flags.append(f"⚖️ Mand min {adj['mm']*100:.0f}%")
            if adj["time"]   > 0.10: flags.append(f"⏳ Temporal {adj['time']*100:.0f}%")
            # Aggravating factors
            if e.get("weapon"):            flags.append("🔫 Weapon/firearm")
            if e.get("child_victim"):      flags.append("👶 Child victim")
            if e.get("position_of_trust"): flags.append("🏛 Position of trust")
            if e.get("gang"):              flags.append("🔴 Gang context")
            if e.get("domestic_violence"): flags.append("🏠 Domestic violence")
            if e.get("hate_crime"):        flags.append("⚠️ Hate crime")
            if e.get("terrorism"):         flags.append("🚨 Terrorism")
            if e.get("vulnerable_victim"): flags.append("🧓 Vulnerable victim")
            if e.get("drug_trafficking"):
                dt = e.get("drug_type","")
                flags.append(f"💊 Drug trafficking{' — ' + dt if dt else ''}")
            # Sentence type attenuation signal
            sent_mod_e = e.get("sent_modifier", 1.0)
            if sent_mod_e <= 0.55: flags.append(f"📋 {e.get('sentence_type','Sentence')} (↓{(1-sent_mod_e)*100:.0f}% weight)")

            # Doc-linked indicator
            has_doc  = bool(e.get("doc_analysis"))
            has_recs = bool(e.get("doc_recs"))
            doc_badge = ""
            if has_doc:
                doc_badge = "<span style='background:#E8F5E9;color:#2E7D32;border-radius:4px;padding:2px 8px;font-size:.70rem;margin-left:6px'>📎 Document linked</span>"

            flag_html = "  ".join([
                f"<span style='background:#f0f0f0;border-radius:4px;padding:2px 8px;font-size:.72rem;color:#555'>{f}</span>"
                for f in flags
            ]) if flags else "<span style='color:#aaa;font-size:.72rem'>No distortion flags</span>"

            # Pre-build badge strings to avoid nested quote conflicts in f-string
            ser_label   = e.get("seriousness_label", "—")
            ser_badge   = f"<span style='background:#f0f0f0;border-radius:4px;padding:1px 7px;font-size:.68rem;color:#555'>⚖️ {ser_label}</span>"
            gang_badge  = (
                "<span style='background:#FDECEA;border-radius:4px;padding:1px 7px;"
                "font-size:.68rem;color:#A32D2D;margin-left:4px'>🔴 Gang context</span>"
                if e.get("gang") else ""
            )
            offence_str = e["offence"]
            court_str   = e.get("court", "")
            jur_str     = e.get("jurisdiction", "")
            sent_str    = e.get("sentence", "") or "Sentence not entered"
            yr_str      = str(e["year"])

            st.markdown(
                f"<div style='border:1px solid #ddd;border-left:4px solid {col_c};"
                f"border-radius:10px;padding:.85rem 1.1rem;margin-bottom:.4rem;background:#fafafa'>"
                f"<div style='display:flex;justify-content:space-between;align-items:flex-start'>"
                f"<div>"
                f"<div style='font-weight:600;font-size:.95rem'>{offence_str}{doc_badge}</div>"
                f"<div style='font-size:.78rem;color:#777;margin-top:2px'>{yr_str} · {court_str} · {jur_str} · {sent_str}</div>"
                f"<div style='margin-top:4px'>{ser_badge}{gang_badge}</div>"
                f"</div>"
                f"<div style='text-align:right;min-width:90px'>"
                f"<div style='font-size:1.35rem;font-weight:700;color:{col_c}'>{cal_pct:.0f}%</div>"
                f"<div style='font-size:.7rem;color:#aaa'>calibrated weight</div>"
                f"<div style='font-size:.7rem;color:#ccc;text-decoration:line-through'>{raw_pct:.0f}% raw</div>"
                f"</div></div>"
                f"<div style='margin-top:.55rem'>{flag_html}</div>"
                f"</div>",
                unsafe_allow_html=True)

            # ── Per-conviction action row ──────────────────────────────────────
            cb1, cb2, cb3 = st.columns([4, 2, 1])
            with cb1:
                # Document attachment expander for this conviction
                with st.expander(f"📎 {'Change document' if has_doc else 'Attach document'} for this conviction", expanded=False):
                    st.caption(f"Attach a trial transcript, bail hearing record, SCE report, or sentencing decision specifically related to the **{e['offence']} ({e['year']})** conviction.")
                    conv_up = st.file_uploader(
                        "Upload document",
                        type=["txt","pdf","docx"],
                        key=f"cr_up_{i}",
                        label_visibility="collapsed"
                    )
                    prov_conv = st.selectbox(
                        "AI provider",
                        ["Claude (Anthropic) ★","GPT-4o (OpenAI)","Gemini (Google)"],
                        key=f"cr_prov_{i}",
                        label_visibility="collapsed"
                    )
                    if st.button(f"Analyse for this conviction", key=f"cr_run_{i}"):
                        if conv_up:
                            with st.spinner(f"Analysing document for {e['offence']} ({e['year']})..."):
                                try:
                                    from document_analyzer import analyze_document, extract_text_from_file
                                    raw_text = extract_text_from_file(conv_up)

                                    conv_prompt = (
                                        f"You are a Canadian criminal law expert advising on a Dangerous Offender "
                                        f"sentencing proceeding under PARVIS. You are analysing a document specifically "
                                        f"related to ONE conviction in the accused's criminal record:\n\n"
                                        f"CONVICTION: {e['offence']}\n"
                                        f"YEAR: {e['year']}\n"
                                        f"COURT: {e['court']}\n"
                                        f"JURISDICTION: {e['jurisdiction']}\n"
                                        f"SENTENCE: {e.get('sentence','unknown')}\n"
                                        f"CURRENT CALIBRATED WEIGHT: {e['cal_weight']*100:.0f}% of nominal\n\n"
                                        f"Review the uploaded document and provide specific findings on:\n"
                                        f"1. BAIL-DENIAL / COERCIVE PLEA (R v Antic [2017] SCC 27): Was this conviction "
                                        f"preceded by extended pre-trial detention? Any evidence of plea pressure? "
                                        f"Quote the relevant passage if present.\n"
                                        f"2. INEFFECTIVE COUNSEL (R v GDB [2000] 1 SCR 520): Any indication of "
                                        f"inadequate legal representation? Missed Gladue submissions? Failure to "
                                        f"challenge tool evidence?\n"
                                        f"3. GLADUE MISAPPLICATION (Morris 2021 ONCA 680 para 97): Was a Gladue report "
                                        f"filed? Was it engaged substantively or cited and ignored? Connection/causation "
                                        f"error present?\n"
                                        f"4. OVER-POLICING / RECORD INFLATION (R v Le [2019] SCC 34): Any evidence "
                                        f"this charge arose from racialised enforcement patterns, carding, or "
                                        f"neighbourhood-based targeting?\n"
                                        f"5. MANDATORY MINIMUM DISTORTION (R v Nur [2015] / Lloyd [2016]): Was a "
                                        f"mandatory minimum in force at the time? Has it since been struck?\n"
                                        f"6. TEMPORAL ATTENUATION: How old is this conviction? What weight should "
                                        f"it carry given the offender's current age and any evidence of behavioural change?\n\n"
                                        f"End with a RECOMMENDATION block in this exact format:\n"
                                        f"RECOMMENDATION:\n"
                                        f"  bail_adj: [0.0-1.0]\n"
                                        f"  counsel_adj: [0.0-1.0]\n"
                                        f"  gladue_adj: [0.0-1.0]\n"
                                        f"  police_adj: [0.0-1.0]\n"
                                        f"  mm_adj: [0.0-1.0]\n"
                                        f"  time_adj: [0.0-1.0]\n"
                                        f"  overall: [KEEP / REDUCE / SIGNIFICANT REDUCTION]\n"
                                        f"  rationale: [one sentence]"
                                    )
                                    prov_key = prov_conv.split()[0].lower()
                                    result = analyze_document(
                                        file_content=raw_text,
                                        provider=prov_key,
                                        custom_prompt=conv_prompt,
                                    )
                                    # Store analysis on the entry itself
                                    st.session_state.criminal_record[i]["doc_analysis"] = result
                                    st.session_state.criminal_record[i]["doc_name"] = conv_up.name

                                    # Parse RECOMMENDATION block for suggested adjustments
                                    import re
                                    recs = {}
                                    for field in ["bail_adj","counsel_adj","gladue_adj","police_adj","mm_adj","time_adj"]:
                                        m = re.search(rf"{field}:\s*([0-9.]+)", result)
                                        if m:
                                            recs[field] = float(np.clip(float(m.group(1)), 0.0, 1.0))
                                    overall_m = re.search(r"overall:\s*(KEEP|REDUCE|SIGNIFICANT REDUCTION)", result, re.IGNORECASE)
                                    recs["overall"] = overall_m.group(1).upper() if overall_m else "REVIEW"
                                    st.session_state.criminal_record[i]["doc_recs"] = recs
                                    st.rerun()
                                except Exception as ex:
                                    st.error(f"Analysis error: {ex}")
                        else:
                            st.warning("Please upload a document first.")

                    # Show analysis result if present
                    if has_doc:
                        doc_analysis = e.get("doc_analysis","")
                        doc_recs     = e.get("doc_recs", {})
                        doc_name     = e.get("doc_name","document")

                        if doc_recs:
                            overall = doc_recs.get("overall","REVIEW")
                            ov_col = {"KEEP":"#3B6D11","REDUCE":"#BA7517","SIGNIFICANT REDUCTION":"#A32D2D"}.get(overall,"#555")
                            st.markdown(
                                f"<div style='background:#f8f8f8;border-radius:8px;padding:.6rem .9rem;margin-top:.4rem'>"
                                f"<span style='font-size:.75rem;color:#666'>Document: <b>{doc_name}</b> · Recommendation: </span>"
                                f"<span style='font-weight:700;color:{ov_col}'>{overall}</span></div>",
                                unsafe_allow_html=True)

                            # Show suggested adjustments as read-only comparison
                            st.markdown("<div style='font-size:.75rem;color:#888;margin-top:.5rem;margin-bottom:.2rem'>Suggested adjustments from document analysis:</div>", unsafe_allow_html=True)
                            adj_cols = st.columns(6)
                            adj_labels = ["bail","counsel","gladue","police","mm","time"]
                            adj_names  = ["Bail","Counsel","Gladue","Police","MM","Time"]
                            for ci,(field,lbl) in enumerate(zip(adj_labels, adj_names)):
                                key_name = f"{field}_adj"
                                if key_name in doc_recs:
                                    cur_val = e["adj"].get(field, 0.0)
                                    sug_val = doc_recs[key_name]
                                    diff = sug_val - cur_val
                                    diff_str = f"+{diff:.2f}" if diff>0 else f"{diff:.2f}"
                                    diff_col = "#A32D2D" if diff>0.05 else "#3B6D11" if diff<-0.05 else "#888"
                                    adj_cols[ci].markdown(
                                        f"<div style='text-align:center'>"
                                        f"<div style='font-size:.68rem;color:#888'>{lbl}</div>"
                                        f"<div style='font-size:.95rem;font-weight:600'>{sug_val:.2f}</div>"
                                        f"<div style='font-size:.65rem;color:{diff_col}'>{diff_str}</div>"
                                        f"</div>", unsafe_allow_html=True)

                            # One-click apply
                            if st.button(f"Apply recommended adjustments", key=f"cr_apply_{i}"):
                                for field in adj_labels:
                                    key_name = f"{field}_adj"
                                    if key_name in doc_recs:
                                        # Map counsel → counsel key in adj dict
                                        adj_key = "bail" if field=="bail" else                                                   "ewert" if field=="counsel" else                                                   "gladue" if field=="gladue" else                                                   "police" if field=="police" else                                                   "mm" if field=="mm" else "time"
                                        st.session_state.criminal_record[i]["adj"][adj_key] = doc_recs[key_name]
                                # Recompute calibrated weight for this entry
                                adj_u = st.session_state.criminal_record[i]["adj"]
                                new_cal = float(np.clip(
                                    1.0 * (1-0.55*adj_u["bail"]) * (1-0.40*adj_u["ewert"]) *
                                    (1-0.35*adj_u["police"]) * (1-0.30*adj_u["gladue"]) *
                                    (1-0.25*adj_u["mm"]) * (1-0.45*adj_u["time"]), 0.05, 1.0))
                                st.session_state.criminal_record[i]["cal_weight"] = new_cal
                                _cr_feed_nodes()
                                st.rerun()

                        with st.expander("Read full document analysis", expanded=False):
                            st.markdown(f"<div class='at'>{doc_analysis}</div>", unsafe_allow_html=True)

            with cb3:
                if st.button("Remove", key=f"cr_del_{i}"):
                    st.session_state.criminal_record.pop(i)
                    _cr_feed_nodes()
                    st.rerun()

        # ── Document analysis integration ──────────────────────────────────────
        st.markdown("---")
        st.markdown("#### 📂 Document-assisted calibration")
        st.caption("Upload prior transcripts, SCE reports, or sentencing decisions. The document analyser will recommend weight adjustments for the record above.")

        cr_up = st.file_uploader("Upload document for record analysis",
            type=["txt","pdf","docx"], key="cr_doc_up")

        if cr_up:
            provider_cr = st.selectbox("AI provider", ["Claude (Anthropic) ★ recommended","GPT-4o (OpenAI)","Gemini (Google)"],
                key="cr_provider")
            if st.button("Analyse document for record calibration", key="cr_analyse"):
                with st.spinner("Analysing document..."):
                    try:
                        from document_analyzer import analyze_document, extract_text_from_file
                        raw_text = extract_text_from_file(cr_up)
                        record_summary = "\n".join([
                            f"{e['year']} — {e['offence']} ({e['jurisdiction']}) — current calibrated weight {e['cal_weight']*100:.0f}%"
                            for e in st.session_state.criminal_record
                        ]) or "No convictions entered yet."

                        cr_prompt = (
                            f"You are a Canadian criminal law expert assisting with a Dangerous Offender "
                            f"sentencing analysis under PARVIS. The following criminal record has been entered:\n"
                            f"{record_summary}\n\n"
                            f"Review the uploaded document and recommend adjustments to the evidentiary weight "
                            f"of each conviction based on what you find. Specifically look for: "
                            f"(1) bail-denial or coercive plea conditions (Antic [2017] SCC 27), "
                            f"(2) ineffective assistance of counsel (GDB [2000] 1 SCR 520), "
                            f"(3) Gladue factor misapplication (Morris 2021 ONCA 680), "
                            f"(4) over-policing patterns (Le [2019] SCC 34), "
                            f"(5) mandatory minimum distortion (Nur/Lloyd), "
                            f"(6) temporal attenuation — old convictions. "
                            f"For each conviction, state: [KEEP / REDUCE / SIGNIFICANT REDUCTION] "
                            f"and cite the specific passage or finding that supports the recommendation."
                        )
                        prov_key = provider_cr.split()[0].lower()
                        result = analyze_document(
                            file_content=raw_text,
                            provider=prov_key,
                            custom_prompt=cr_prompt,
                        )
                        st.session_state.cr_analysis = result
                    except Exception as ex:
                        st.error(f"Analysis error: {ex}")

        if "cr_analysis" in st.session_state and st.session_state.cr_analysis:
            st.markdown("**Document analysis — calibration recommendations:**")
            st.markdown(f"<div class='at'>{st.session_state.cr_analysis}</div>",
                unsafe_allow_html=True)
            st.caption("Review recommendations above and adjust individual conviction sliders accordingly. Changes update Node 20 in real time.")

        # ── Doctrinal footnotes ────────────────────────────────────────────────
        with st.expander("📚 Doctrinal basis for record calibration"):
            for key,(name,col,cite) in CORR_REFS.items():
                st.markdown(f"<div style='border-left:3px solid #{col};padding:.4rem .8rem;"
                    f"margin-bottom:.5rem'><b style='color:#{col}'>{name}</b><br>"
                    f"<span style='font-size:.8rem;color:#555'>{cite}</span></div>",
                    unsafe_allow_html=True)

        if st.button("Clear entire record", key="cr_clear"):
            st.session_state.criminal_record = []
            st.session_state.cr_doc_adj = {}
            st.session_state.doc_adj = {k:v for k,v in st.session_state.doc_adj.items() if k not in [7,14,12]}
            st.rerun()

    else:
        st.info("No convictions entered yet. Use the form above to add prior criminal record entries.")

    run_inf(); P=st.session_state.posteriors
    st.success(f"Node 20: **{P[20]*100:.1f}%** · {rb(P[20])[0]}")


# ── T10: Scenarios — side-by-side comparison ─────────────────────────────────
with TABS[9]:
    st.markdown("### Scenario comparison")
    st.caption("Save the current profile as a named scenario and compare up to four profiles side by side. Shows how distortion corrections shift DO designation risk.")

    P_sc = st.session_state.posteriors
    saved = st.session_state.saved_scenarios

    # ── Save current scenario ─────────────────────────────────────────────────
    sc1, sc2 = st.columns([3,1])
    with sc1:
        sc_name = st.text_input("Scenario name", placeholder="e.g. Offender A — no Gladue factors applied", key="sc_name")
    with sc2:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        if st.button("💾 Save current profile", key="sc_save", use_container_width=True):
            if sc_name.strip():
                snap = {
                    "name":       sc_name.strip(),
                    "do_risk":    P_sc[20],
                    "posteriors": dict(P_sc),
                    "gladue":     list(st.session_state.gladue_checked),
                    "sce":        list(st.session_state.sce_checked),
                    "conn":       st.session_state.conn,
                    "scefw":      st.session_state.scefw,
                    "doc_adj":    dict(st.session_state.doc_adj),
                    "cr_count":   len(st.session_state.criminal_record),
                    "cr_mean_wt": float(np.mean([e["cal_weight"] for e in st.session_state.criminal_record])) if st.session_state.criminal_record else None,
                    "cr_pattern": st.session_state.cr_doc_adj.get("escalation",{}).get("pattern",""),
                    "saved_at":   datetime.now().strftime("%H:%M"),
                }
                saved[sc_name.strip()] = snap
                st.session_state.saved_scenarios = saved
                st.success(f"Saved: **{sc_name.strip()}** — DO risk {snap['do_risk']*100:.1f}%")
            else:
                st.warning("Please enter a scenario name.")

    if not saved:
        st.info("No scenarios saved yet. Configure a case profile and click **Save current profile** above. Save a second profile with different settings to compare them side by side.")
    else:
        st.markdown("---")
        st.markdown(f"#### {len(saved)} saved scenario(s)")

        # ── Comparison chart ──────────────────────────────────────────────────
        sc_names  = list(saved.keys())
        sc_risks  = [saved[n]["do_risk"] * 100 for n in sc_names]
        sc_cols   = ["#3B6D11" if r < 35 else "#BA7517" if r < 55 else "#A32D2D" for r in sc_risks]

        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches

        fig, ax = plt.subplots(figsize=(max(6, len(sc_names)*2.2), 4.5), facecolor="#fafafa")
        bars = ax.bar(sc_names, sc_risks, color=sc_cols, alpha=0.85,
                      width=0.55, edgecolor="white", linewidth=1.5)

        # Threshold lines
        ax.axhline(35, color="#BA7517", linestyle="--", linewidth=1, alpha=0.6)
        ax.axhline(55, color="#A32D2D", linestyle="--", linewidth=1, alpha=0.6)
        ax.text(len(sc_names)-0.5, 35.5, "Moderate threshold (35%)", fontsize=8, color="#BA7517")
        ax.text(len(sc_names)-0.5, 55.5, "Elevated threshold (55%)", fontsize=8, color="#A32D2D")

        # Value labels on bars
        for bar, val in zip(bars, sc_risks):
            ax.text(bar.get_x() + bar.get_width()/2, val + 0.8,
                    f"{val:.1f}%", ha="center", va="bottom",
                    fontweight="bold", fontsize=11, color="#1B2A4A")

        ax.set_ylim(0, min(100, max(sc_risks) + 12))
        ax.set_ylabel("DO Designation Risk (%)", fontsize=10, color="#555")
        ax.set_facecolor("#fafafa")
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=9, rotation=10)
        ax.set_title("DO Designation Risk — Scenario Comparison (Node 20)", fontsize=11,
                     color="#1B2A4A", pad=10)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # ── Detailed cards ────────────────────────────────────────────────────
        st.markdown("#### Scenario detail")
        card_cols = st.columns(min(len(saved), 3))
        for ci, (name, snap) in enumerate(saved.items()):
            col_idx = ci % min(len(saved), 3)
            with card_cols[col_idx]:
                bl_s, bc_s, bg_s = rb(snap["do_risk"])
                # Distortion corrections summary
                dist_nodes = {5:"Ewert",6:"Counsel",7:"Bail",9:"FASD",
                              10:"IntGen",11:"NoCult",12:"Gladue",14:"Police",15:"Temporal"}
                active_dist = [lbl for nid,lbl in dist_nodes.items()
                               if snap["posteriors"].get(nid,0) > 0.35]
                gladue_ct = len(snap.get("gladue",[]))
                sce_ct    = len(snap.get("sce",[]))

                st.markdown(
                    f"<div style='border:1px solid {bc_s}44;border-top:4px solid {bc_s};"
                    f"border-radius:10px;padding:.9rem;background:{bg_s};margin-bottom:.5rem'>"
                    f"<div style='font-weight:700;font-size:.92rem;color:#1B2A4A;margin-bottom:4px'>"
                    f"{name}</div>"
                    f"<div style='font-size:1.9rem;font-weight:800;font-family:monospace;color:{bc_s}'>"
                    f"{snap['do_risk']*100:.1f}%</div>"
                    f"<div style='font-size:.78rem;font-weight:600;color:{bc_s}'>{bl_s}</div>"
                    f"<hr style='margin:6px 0;border-color:{bc_s}33'>"
                    f"<div style='font-size:.75rem;color:#555'>"
                    f"Gladue factors: <b>{gladue_ct}</b><br>"
                    f"Morris/Ellis SCE: <b>{sce_ct}</b> · Connection: <b>{snap.get('conn','—')}</b><br>"
                    f"{'Criminal record: <b>' + str(snap['cr_count']) + ' conv · ' + str(int(snap['cr_mean_wt']*100)) + '% cal. wt</b><br>' if snap.get('cr_count') else ''}"
                    f"Active distortions: <b>{', '.join(active_dist) if active_dist else 'none'}</b>"
                    f"</div>"
                    f"<div style='font-size:.68rem;color:#aaa;margin-top:4px'>Saved {snap.get('saved_at','')}</div>"
                    f"</div>",
                    unsafe_allow_html=True)
                if st.button("🗑 Remove", key=f"sc_del_{name}", use_container_width=True):
                    del st.session_state.saved_scenarios[name]
                    st.rerun()

        # ── Delta analysis ────────────────────────────────────────────────────
        if len(saved) >= 2:
            st.markdown("---")
            st.markdown("#### Delta analysis — pairwise risk shifts")
            sc_list = list(saved.items())
            for i in range(len(sc_list)):
                for j in range(i+1, len(sc_list)):
                    na, sa = sc_list[i]
                    nb, sb = sc_list[j]
                    delta = (sb["do_risk"] - sa["do_risk"]) * 100
                    arrow = "↑" if delta > 0 else "↓"
                    d_col = "#A32D2D" if delta > 5 else "#3B6D11" if delta < -5 else "#BA7517"
                    gladue_d = len(sb.get("gladue",[])) - len(sa.get("gladue",[]))
                    sce_d    = len(sb.get("sce",[])) - len(sa.get("sce",[]))
                    st.markdown(
                        f"<div style='background:#f8f8f8;border-radius:8px;padding:.6rem .9rem;"
                        f"margin-bottom:.4rem;font-size:.83rem'>"
                        f"<b>{na}</b> → <b>{nb}</b>:  "
                        f"<span style='color:{d_col};font-weight:700;font-size:1.05rem'>"
                        f"{arrow} {abs(delta):.1f} pp</span>"
                        f"<span style='color:#888;margin-left:12px'>"
                        f"Gladue Δ{gladue_d:+d}  ·  SCE Δ{sce_d:+d}  ·  "
                        f"Connection: {sa.get('conn','—')} → {sb.get('conn','—')}</span>"
                        f"</div>",
                        unsafe_allow_html=True)

        if st.button("🗑 Clear all scenarios", key="sc_clear_all"):
            st.session_state.saved_scenarios = {}
            st.rerun()


# ── T9: Audit report ──────────────────────────────────────────────────────────
with TABS[11]:
    st.markdown("### Audit report")
    st.caption("Full inference documentation — exportable for legal review and viva presentation.")
    Pa=st.session_state.posteriors;da=Pa[20];bla,bca,_=rb(da)
    cG=[f for f in GF if f["id"] in st.session_state.gladue_checked]
    cS=[f for f in SF if f["id"] in st.session_state.sce_checked]
    mx=cmult()

    def sec(t): return f"\n{'─'*60}\n  {t}\n{'─'*60}"

    rpt=f"""╔══════════════════════════════════════════════════════════════╗
║                        P A R V I S                          ║
║        Probabilistic and Analytical Reasoning               ║
║        Virtual Intelligence System · Xavier 7               ║
╚══════════════════════════════════════════════════════════════╝

  Prepared by:    Jeinis Patel, PhD Candidate and Barrister
  Institution:    University of London
  Initiative:     Ethical AI Initiative
  Generated:      {datetime.now().strftime('%d %B %Y · %H:%M')}
  Engine:         pgmpy Variable Elimination (genuine Bayesian inference)
{sec('INFERENCE OUTPUT')}
  Node 20 — DO Designation Risk:   {da*100:.2f}%   [{bla.upper()}]

  This figure represents the posterior probability of Dangerous Offender
  designation given all upstream evidence, corrections, and doctrinal
  adjustments applied. It models DESIGNATION RISK — not intrinsic
  dangerousness. This distinction is the thesis's central normative
  contribution.
{sec('DOCTRINAL FRAMEWORK')}
  ► R v Gladue [1999] 1 SCR 688
  ► R v Ipeelee [2012] SCC 13
  ► R v Morris 2021 ONCA 680 (para 97 connection gate)
    Active framework: {st.session_state.scefw.upper()}
    Connection: {st.session_state.conn.upper()} · Multiplier: {mx:.2f}
  ► R v Ellis 2022 BCCA 278
  ► Ewert v Canada [2018] SCC 30
  ► R v Boutilier 2017 SCC 64
  ► R v Natomagan 2022 ABCA 48
{sec('GLADUE FACTOR CHECKLIST')}"""

    if cG:
        for f in cG: rpt+=f"\n  [✓] {f['l']}\n       → Node {f['n']}  (+{f['w']*100:.0f}%)"
    else: rpt+="\n  No Gladue factors selected."

    rpt+=sec("MORRIS / ELLIS SOCIAL CONTEXT EVIDENCE")
    if cS:
        for f in cS: rpt+=f"\n  [✓] {f['l']}\n       → Node {f['n']}  (+{f['w']*mx*100:.1f}% after connection weight {mx:.2f})"
    else: rpt+="\n  No Morris/Ellis SCE factors selected."

    if st.session_state.doc_adj:
        rpt+=sec("DOCUMENT ANALYSIS ADJUSTMENTS")
        for nid,d in st.session_state.doc_adj.items():
            m=NODE_META.get(nid,{})
            rpt+=f"\n  [✓] N{nid} {m.get('name','')}: {'↑' if d>0 else '↓'} {abs(d):.2f}"

    rpt+=sec("RISK FACTOR POSTERIORS (Variable Elimination)")
    for nid in NODE_META:
        if NODE_META[nid]["type"]=="risk" and nid!=20:
            rpt+=f"\n  N{str(nid).rjust(2)}  {NODE_META[nid]['short'].ljust(30)} {Pa.get(nid,.5)*100:5.1f}%"

    rpt+=sec("SYSTEMIC DISTORTION CORRECTIONS")
    for nid in NODE_META:
        if NODE_META[nid]["type"] not in ("risk","output") and nid!=20:
            rpt+=f"\n  N{str(nid).rjust(2)}  {NODE_META[nid]['short'].ljust(30)} {Pa.get(nid,.5)*100:5.1f}%"

    # ── Criminal Record section in audit report ──────────────────────────────
    cr_rec = st.session_state.criminal_record
    if cr_rec:
        rpt += sec("CALIBRATED CRIMINAL RECORD")
        esc_info = st.session_state.cr_doc_adj.get("escalation", {})
        esc_pat  = esc_info.get("pattern", "insufficient").title()
        rpt += f"\n  Convictions entered:     {len(cr_rec)}"
        cal_wts = [e["cal_weight"] for e in cr_rec]
        rpt += f"\n  Mean calibrated weight:  {float(np.mean(cal_wts))*100:.0f}% of nominal"
        rpt += f"\n  Pattern (Boutilier):     {esc_pat}"
        rpt += f"\n  {esc_info.get('note','')}"
        rpt += f"\n"
        for e in cr_rec:
            cal_pct = e["cal_weight"] * 100
            rpt += f"\n  [{e['year']}] {e['offence']}"
            rpt += f"\n       Court:       {e.get('court','—')}  ·  {e.get('jurisdiction','')}"
            rpt += f"\n       Seriousness: {e.get('seriousness_label','—')}"
            rpt += f"\n       Cal. weight: {cal_pct:.0f}% retained  (raw 100%)"
            adj = e.get("adj", {})
            dists = []
            if adj.get("bail",0)>0.1:   dists.append(f"bail-denial {adj['bail']*100:.0f}%")
            if adj.get("ewert",0)>0.1:  dists.append(f"Ewert {adj['ewert']*100:.0f}%")
            if adj.get("police",0)>0.1: dists.append(f"over-policing {adj['police']*100:.0f}%")
            if adj.get("gladue",0)>0.1: dists.append(f"Gladue misapplication {adj['gladue']*100:.0f}%")
            if adj.get("mm",0)>0.05:    dists.append(f"mandatory minimum {adj['mm']*100:.0f}%")
            if adj.get("time",0)>0.1:   dists.append(f"temporal attenuation {adj['time']*100:.0f}%")
            if e.get("gang"):           dists.append("gang / organized crime context")
            if dists:
                rpt += f"\n       Distortions: {', '.join(dists)}"
            if e.get("doc_analysis"):
                rpt += f"\n       [Document analysis attached — see full record]"
            rpt += "\n"
        # Record reliability signal
        n2_from_cr = st.session_state.cr_doc_adj.get(2, 0)
        if n2_from_cr:
            rpt += f"\n  → N2 (violent history) calibrated signal: {n2_from_cr*100:.1f}%"
            rpt += f"\n    (feeds directly into Node 20 DO designation risk)"

    qbt=format_report(st.session_state.qdiags) if st.session_state.qdiags else "(QBism pending)"
    rpt+=f"\n\n{qbt}"
    rpt+=sec("ARCHITECTURAL NOTES")
    rpt+="""
  Inference:   pgmpy Variable Elimination (genuine Bayesian inference)
  Node 20:     Calibrated post-VE — distortion nodes REDUCE effective
               risk weight, consistent with thesis argument.

  CPTs encode normative priors grounded in doctrine — not empirical
  frequencies. Extended Bayesian tradition: subjective, robust,
  decision-theoretic Bayesianism.

  ─────────────────────────────────────────────────────────────────
  PARVIS Xavier 7  ·  Research use only
  NOT for deployment in live proceedings

  © Jeinis Patel, PhD Candidate and Barrister
  Ethical AI Initiative · University of London
"""

    # ── Enhanced report display ────────────────────────────────────────────────
    st.markdown(f"<div class='at'>{rpt}</div>", unsafe_allow_html=True)

    # ── Criminal record section in report ──────────────────────────────────────
    cr_rec = st.session_state.criminal_record
    if cr_rec:
        esc_info = st.session_state.cr_doc_adj.get("escalation", {})
        st.markdown(
            f"<div class='at' style='margin-top:.8rem'>"
            f"{'─'*60}\n  CALIBRATED CRIMINAL RECORD\n{'─'*60}\n" +
            "\n".join([
                f"  [{e['year']}] {e['offence']} · {e.get('jurisdiction','')}\n"
                f"    Seriousness: {e.get('seriousness_label','—')} · "
                f"Calibrated weight: {e['cal_weight']*100:.0f}% of nominal\n"
                f"    Distortions: bail={e['adj']['bail']:.2f} "
                f"police={e['adj']['police']:.2f} "
                f"gladue={e['adj']['gladue']:.2f} "
                f"time={e['adj']['time']:.2f}"
                + (f"\n    Gang context: YES" if e.get("gang") else "")
                for e in cr_rec
            ]) +
            f"\n\n  Pattern (Boutilier): {esc_info.get('pattern','—').title()}\n"
            f"  {esc_info.get('note','')}\n{'─'*60}</div>",
            unsafe_allow_html=True)

    st.markdown("---")

    # ── Export functions — reload module each time to bust Streamlit cache ────
    import importlib, audit_export as _ae
    importlib.reload(_ae)

    def _build_docx():
        return _ae.build_docx(
            Pa=Pa, da=da, bla=bla, cG=cG, cS=cS, mx=mx,
            cr_rec=st.session_state.criminal_record,
            cr_doc_adj=st.session_state.cr_doc_adj,
            doc_adj=st.session_state.doc_adj,
            scefw=st.session_state.scefw,
            conn=st.session_state.conn,
            qdiags=st.session_state.qdiags,
            NODE_META=NODE_META,
        )

    def _build_pdf():
        return _ae.build_pdf(
            Pa=Pa, da=da, bla=bla, cG=cG, cS=cS, mx=mx,
            cr_rec=st.session_state.criminal_record,
            cr_doc_adj=st.session_state.cr_doc_adj,
            scefw=st.session_state.scefw,
            conn=st.session_state.conn,
            qdiags=st.session_state.qdiags,
            NODE_META=NODE_META,
        )

        # ── Export buttons ─────────────────────────────────────────────────────────
    st.markdown("#### Export")
    ec1, ec2, ec3 = st.columns(3)

    with ec1:
        try:
            docx_bytes = _build_docx()
            st.download_button(
                "📄 Download Word (.docx)",
                data=docx_bytes,
                file_name=f"PARVIS_Audit_{datetime.now().strftime('%Y%m%d_%H%M')}.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                use_container_width=True)
        except Exception as ex:
            st.error(f"Word export error: {ex}")

    with ec2:
        try:
            pdf_bytes = _build_pdf()
            st.download_button(
                "📋 Download PDF",
                data=pdf_bytes,
                file_name=f"PARVIS_Audit_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                mime="application/pdf",
                use_container_width=True)
        except Exception as ex:
            st.error(f"PDF export error: {ex}")

    with ec3:
        st.download_button(
            "📝 Download TXT",
            data=rpt.encode(),
            file_name=f"PARVIS_Audit_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
            mime="text/plain",
            use_container_width=True)

    st.markdown(
        "<div class='parvis-footer'>"
        "P.A.R.V.I.S &nbsp;·&nbsp; Ethical AI Initiative &nbsp;·&nbsp; "
        "University of London &nbsp;·&nbsp; "
        "Jeinis Patel, PhD Candidate and Barrister &nbsp;·&nbsp; "
        "Research use only &nbsp;·&nbsp; © 2026</div>",
        unsafe_allow_html=True)

    with st.expander("⚛️ QBism diagnostics (.txt)"):
        qbo=format_report(st.session_state.qdiags) if st.session_state.qdiags else ""
