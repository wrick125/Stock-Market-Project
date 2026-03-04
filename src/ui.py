"""
src/ui.py — Streamlit UI helpers and CSS styling
"""

import streamlit as st


# ─────────────────────────────────────────────────────────────
# CSS Styling
# ─────────────────────────────────────────────────────────────

def inject_css():

    st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Syne:wght@500;700&family=Inter:wght@300;400;500&display=swap');

.stApp {
    background-color: #0b1120;
}

section[data-testid="stSidebar"] {
    background-color: #060d18;
}

.block-container {
    padding-top: 1rem;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Header */

.tt-header {
    background: linear-gradient(135deg,#0f1923,#1a2942,#0f2744);
    border: 1px solid #1e3a5f;
    border-radius: 14px;
    padding: 1.6rem;
    margin-bottom: 1.5rem;
}

.tt-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.1rem;
    font-weight: 700;
    background: linear-gradient(90deg,#38bdf8,#818cf8,#e879f9);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.tt-subtitle {
    font-family: 'DM Mono', monospace;
    font-size: 0.75rem;
    color: #94a3b8;
}

/* Section headers */

.section-header {
    font-family: 'Syne', sans-serif;
    font-size: 1.1rem;
    font-weight: 600;
    border-left: 3px solid #38bdf8;
    padding-left: 0.6rem;
    margin: 1.5rem 0 0.8rem 0;
}

/* Sidebar labels */

.sidebar-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    color: #38bdf8;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 0.2rem;
}

/* Metrics */

[data-testid="metric-container"] {
    background: #111827;
    border: 1px solid #1e3a5f;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────

def render_header():

    st.markdown("""
<div class="tt-header">
<div class="tt-title">📈 Ticker-Teller</div>
<div class="tt-subtitle">LSTM STOCK FORECASTING × MONTE CARLO UNCERTAINTY</div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# Section header
# ─────────────────────────────────────────────────────────────

def section_header(text: str):

    st.markdown(
        f'<div class="section-header">{text}</div>',
        unsafe_allow_html=True
    )


# ─────────────────────────────────────────────────────────────
# Signal badge
# ─────────────────────────────────────────────────────────────

def signal_badge(signal: str, badge_class: str):

    colors = {
        "badge-bull": "#4ade80",
        "badge-bear": "#f87171",
        "badge-neut": "#cbd5e1"
    }

    st.markdown(
        f"""
<div style="margin:0.6rem 0;font-family:DM Mono">
AI SIGNAL:
<span style="
background:#111827;
border:1px solid #1e3a5f;
padding:4px 10px;
border-radius:6px;
color:{colors.get(badge_class,'#cbd5e1')}
">
{signal}
</span>
</div>
""",
        unsafe_allow_html=True
    )


# ─────────────────────────────────────────────────────────────
# Train / Val / Test indicator
# ─────────────────────────────────────────────────────────────

def split_pills(n_train, n_val, n_test):

    st.markdown(
        f"""
<div style="margin-bottom:1rem;font-family:DM Mono">
<span style="background:#1e3a5f;padding:3px 8px;border-radius:20px;color:#7dd3fc;margin-right:6px">
TRAIN {n_train}
</span>

<span style="background:#2d1f52;padding:3px 8px;border-radius:20px;color:#c4b5fd;margin-right:6px">
VAL {n_val}
</span>

<span style="background:#14532d;padding:3px 8px;border-radius:20px;color:#86efac">
TEST {n_test}
</span>
</div>
""",
        unsafe_allow_html=True
    )


# ─────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────

POPULAR_STOCKS = {
    "Apple": "AAPL",
    "Microsoft": "MSFT",
    "Tesla": "TSLA",
    "NVIDIA": "NVDA",
    "Amazon": "AMZN",
    "Google": "GOOGL",
    "Meta": "META",
    "Netflix": "NFLX",
    "AMD": "AMD",
    "Intel": "INTC",
}


def render_sidebar():

    with st.sidebar:

        st.markdown(
            '<div class="sidebar-label">Popular Stocks</div>',
            unsafe_allow_html=True
        )

        stock_name = st.selectbox(
            "",
            list(POPULAR_STOCKS.keys()),
            index=0,
            label_visibility="collapsed"
        )

        ticker = POPULAR_STOCKS[stock_name]

        st.markdown(
            '<div class="sidebar-label" style="margin-top:1rem">Custom Ticker</div>',
            unsafe_allow_html=True
        )

        custom = st.text_input(
            "",
            value="",
            label_visibility="collapsed"
        )

        if custom:
            ticker = custom.upper().strip()

        st.markdown(
            '<div class="sidebar-label" style="margin-top:1rem">Historical Data</div>',
            unsafe_allow_html=True
        )

        period = st.slider("", 365, 1825, 730, label_visibility="collapsed")

        st.markdown(
            '<div class="sidebar-label" style="margin-top:1rem">Sequence Length</div>',
            unsafe_allow_html=True
        )

        seq_length = st.slider("", 10, 120, 60, label_visibility="collapsed")

        st.markdown(
            '<div class="sidebar-label" style="margin-top:1rem">Forecast Horizon</div>',
            unsafe_allow_html=True
        )

        forecast_days = st.slider("", 1, 30, 5, label_visibility="collapsed")

        st.markdown(
            '<div class="sidebar-label" style="margin-top:1rem">Training Epochs</div>',
            unsafe_allow_html=True
        )

        epochs = st.slider("", 10, 200, 50, label_visibility="collapsed")

        st.markdown(
            '<div class="sidebar-label" style="margin-top:1rem">Early Stop Patience</div>',
            unsafe_allow_html=True
        )

        patience = st.slider("", 3, 20, 10, label_visibility="collapsed")

    return dict(
        ticker=ticker,
        period=period,
        seq_length=seq_length,
        forecast_days=forecast_days,
        epochs=epochs,
        patience=patience
    )


# ─────────────────────────────────────────────────────────────
# About tab
# ─────────────────────────────────────────────────────────────

def render_about_tab():

    st.markdown("""
### About Ticker-Teller

This application uses a **deep learning LSTM model** to forecast stock prices.

Features included:

• OHLCV market data  
• Technical indicators (RSI, SMA)  
• LSTM sequence modelling  
• Monte Carlo uncertainty estimation  
• Early stopping optimisation

⚠️ This tool is **educational only** and not financial advice.
""")