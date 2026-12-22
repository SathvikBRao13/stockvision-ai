"""StockVision AI — Stock Price Prediction Using Sentimental Analysis.

Six-stage modular pipeline (VTU / EPCET Project Report, Dept. of CSE - AI & ML, 2026-27):
  data_collection -> preprocessing -> sentiment_analysis ->
  feature_engineering -> predictive_modelling -> evaluation & visualization.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Dict

import pandas as pd
import streamlit as st

from modules.data_collection import (
    SUPPORTED_TICKERS,
    fetch_market_data_yf,
    fetch_news_data_yf,
    generate_sample_news_demo,
    load_market_data_csv,
    load_news_data_csv,
)
from modules.evaluation import (
    build_requirement_traceability_matrix,
    evaluate_all_models,
)
from modules.feature_engineering import build_hybrid_dataset
from modules.predictive_modelling import run_comparative_modelling
from modules.preprocessing import preprocess_market_data, preprocess_text_data
from modules.sentiment_analysis import score_and_align_sentiment
from modules.visualization import (
    plot_actual_vs_predicted,
    plot_candlestick_technicals,
    plot_model_error_comparison,
    plot_price_sentiment_overlay,
    plot_residuals,
    plot_rsi_macd,
    plot_sentiment_distribution,
    plot_sentiment_trend,
    plot_training_loss,
)


st.set_page_config(
    page_title="StockVision AI",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# True-black dark-slate stylesheet (clean OLED contrast, tabular numbers)
st.markdown(
    """
    <style>
    .stApp {
        background-color: #050507;
        background-image:
            radial-gradient(680px circle at 28% 30%, rgba(var(--amb-rgb, 56, 189, 248), var(--amb-alpha, 0.11)), transparent 65%),
            radial-gradient(760px circle at 74% 58%, rgba(var(--amb-sec, 45, 212, 191), var(--amb-sec-alpha, 0.08)), transparent 68%);
        background-attachment: fixed;
        color: #f4f4f5;
    }
    .block-container {
        padding-top: 3.6rem;
        padding-bottom: 2.5rem;
        padding-left: 2.2rem;
        padding-right: 2.2rem;
        max-width: 100%;
    }
    [data-testid="stPlotlyChart"] {
        border: 1px solid transparent;
        border-radius: 8px;
        overflow: hidden;
        transition: box-shadow 0.35s ease, border-color 0.35s ease;
        box-shadow: 0 0 36px -14px rgba(var(--amb-rgb, 56, 189, 248), var(--amb-card-alpha, 0.14));
    }
    [data-testid="stPlotlyChart"]:hover {
        border-color: rgba(var(--amb-rgb, 56, 189, 248), 0.36);
        box-shadow: 0 0 48px -10px rgba(var(--amb-rgb, 56, 189, 248), var(--amb-card-hover, 0.30));
    }

    /* Keep loading spinners and top status widget fully visible without static borders */
    [data-testid="stSpinner"] {
        background-color: rgba(12, 13, 18, 0.72);
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 12px 16px;
        margin: 8px 0 14px 0;
        color: #f4f4f5 !important;
        max-width: 100%;
        box-sizing: border-box;
        overflow-wrap: break-word;
    }
    [data-testid="stSpinner"] p,
    [data-testid="stSpinner"] span {
        color: #f4f4f5 !important;
    }
    [data-testid="stStatusWidget"] {
        right: 1rem !important;
        top: 0.55rem !important;
        max-width: calc(100vw - 2rem);
    }

    /* Seamless transparent top header bar + pill hover highlight on top-right controls */
    [data-testid="stHeader"] {
        background: transparent !important;
        backdrop-filter: none !important;
        border-bottom: none !important;
    }
    [data-testid="stHeader"] button,
    [data-testid="stHeader"] a,
    [data-testid="collapsedControl"] button,
    [data-testid="stExpandSidebarButton"] {
        color: #f4f4f5 !important;
        border-radius: 999px !important;
        padding: 4px 10px !important;
        transition: background-color 0.2s ease, color 0.2s ease, box-shadow 0.2s ease !important;
    }
    [data-testid="stHeader"] button:hover,
    [data-testid="stHeader"] a:hover,
    [data-testid="collapsedControl"] button:hover,
    [data-testid="stExpandSidebarButton"]:hover {
        background-color: rgba(var(--amb-rgb, 56, 189, 248), 0.18) !important;
        color: #ffffff !important;
        box-shadow: 0 0 16px -4px rgba(var(--amb-rgb, 56, 189, 248), 0.45) !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #07080b;
        background-image:
            radial-gradient(420px circle at 18% 14%, rgba(var(--amb-rgb, 56, 189, 248), calc(var(--amb-alpha, 0.11) * 0.85)), transparent 70%),
            radial-gradient(460px circle at 85% 88%, rgba(var(--amb-sec, 45, 212, 191), calc(var(--amb-sec-alpha, 0.08) * 0.90)), transparent 72%);
        border-right: none;
    }
    [data-testid="stSidebar"] .block-container {
        padding-top: 1.4rem;
    }
    .sb-brand {
        font-size: 1.05rem;
        font-weight: 600;
        color: #f4f4f5;
        letter-spacing: -0.01em;
        margin-bottom: 0.25rem;
    }
    .sb-sub {
        font-size: 0.78rem;
        color: #a1a1aa;
        margin-bottom: 1.1rem;
    }
    .sb-section {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #71717a;
        margin: 1.1rem 0 0.45rem 0;
        padding-top: 0.85rem;
        border-top: none;
    }

    /* Typography */
    h1, h2, h3, h4 {
        color: #f4f4f5 !important;
        letter-spacing: -0.015em;
    }
    .chart-title {
        font-size: 0.95rem;
        font-weight: 600;
        color: #f4f4f5;
        margin: 0.75rem 0 0.1rem 0;
    }
    .chart-sub {
        font-size: 0.79rem;
        color: #a1a1aa;
        margin: 0 0 0.45rem 0;
    }
    .section-head {
        font-size: 1.05rem;
        font-weight: 600;
        color: #f4f4f5;
        margin: 0.9rem 0 0.25rem 0;
    }
    .section-note {
        font-size: 0.82rem;
        color: #a1a1aa;
        margin: 0 0 0.75rem 0;
    }

    .brand-hero {
        margin: 0 0 14px 0;
    }
    .brand-title {
        font-size: 2.35rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        line-height: 1.1;
        background: linear-gradient(95deg, #f4f4f5 15%, rgb(var(--amb-rgb, 56, 189, 248)) 72%, rgb(var(--amb-sec, 45, 212, 191)) 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        display: inline-block;
    }
    .brand-sub {
        font-size: 0.86rem;
        color: #a1a1aa;
        margin-top: 4px;
    }

    /* Quiet editorial header */
    .hdr-wrap {
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        flex-wrap: wrap;
        gap: 16px;
        padding-bottom: 14px;
        margin-bottom: 18px;
        border-bottom: none;
    }
    .hdr-ticker-row {
        display: flex;
        align-items: baseline;
        gap: 10px;
        flex-wrap: wrap;
    }
    .hdr-symbol {
        font-size: 1.6rem;
        font-weight: 700;
        color: #ffffff;
        letter-spacing: -0.02em;
    }
    .hdr-company {
        font-size: 0.95rem;
        font-weight: 400;
        color: #a1a1aa;
    }
    .hdr-meta {
        font-size: 0.8rem;
        color: #71717a;
        margin-top: 4px;
    }
    .hdr-meta span {
        color: #d4d4d8;
    }
    .hdr-price-block {
        text-align: right;
    }
    .hdr-price {
        font-size: 1.6rem;
        font-weight: 600;
        color: #ffffff;
        font-variant-numeric: tabular-nums;
        line-height: 1.15;
    }
    .hdr-delta-up {
        font-size: 0.84rem;
        color: #22c55e;
        font-variant-numeric: tabular-nums;
    }
    .hdr-delta-down {
        font-size: 0.84rem;
        color: #ef4444;
        font-variant-numeric: tabular-nums;
    }

    /* Borderless KPI cards that highlight on hover */
    [data-testid="stMetric"] {
        background-color: rgba(12, 13, 18, 0.72) !important;
        border: 1px solid transparent !important;
        border-radius: 8px !important;
        padding: 12px 14px !important;
        box-shadow: none !important;
        transition: border-color 0.25s ease, background-color 0.25s ease, box-shadow 0.25s ease;
    }
    [data-testid="stMetric"]:hover {
        background-color: rgba(16, 18, 24, 0.92) !important;
        border-color: rgba(var(--amb-rgb, 56, 189, 248), 0.36) !important;
        box-shadow: 0 0 24px -8px rgba(var(--amb-rgb, 56, 189, 248), 0.35) !important;
    }
    [data-testid="stMetricLabel"] p,
    [data-testid="stMetricLabel"] div {
        color: #a1a1aa !important;
        font-size: 0.74rem !important;
        font-weight: 500 !important;
        text-transform: none !important;
        letter-spacing: 0 !important;
    }
    [data-testid="stMetricValue"] div {
        color: #f4f4f5 !important;
        font-size: 1.28rem !important;
        font-weight: 600 !important;
        font-variant-numeric: tabular-nums;
    }

    /* Signal cell */
    .sig-box {
        background: rgba(12, 13, 18, 0.72);
        border: 1px solid transparent;
        border-radius: 8px;
        padding: 12px 14px;
        min-height: 82px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        transition: border-color 0.25s ease, background-color 0.25s ease, box-shadow 0.25s ease;
    }
    .sig-box:hover {
        background: rgba(16, 18, 24, 0.92);
        border-color: rgba(var(--amb-rgb, 56, 189, 248), 0.36);
        box-shadow: 0 0 24px -8px rgba(var(--amb-rgb, 56, 189, 248), 0.35);
    }
    .sig-label {
        font-size: 0.74rem;
        color: #a1a1aa;
        font-weight: 500;
    }
    .sig-value {
        font-size: 1.2rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    .sig-sub {
        font-size: 0.72rem;
        color: #71717a;
    }
    .c-green { color: #22c55e; }
    .c-red { color: #ef4444; }
    .c-amber { color: #eab308; }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 20px;
        border-bottom: none;
    }
    .stTabs [data-baseweb="tab"] {
        height: 40px;
        padding: 0 8px;
        border-radius: 6px;
        color: #71717a !important;
        font-size: 0.88rem;
        font-weight: 500;
        background: transparent;
        transition: color 0.2s ease, background-color 0.2s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #f4f4f5 !important;
        background: rgba(var(--amb-rgb, 56, 189, 248), 0.10);
    }
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        color: #f4f4f5 !important;
        border-bottom: 2px solid rgb(var(--amb-rgb, 56, 189, 248)) !important;
    }

    /* Clean news list items */
    .news-item {
        padding: 11px 12px;
        border-radius: 8px;
        border: 1px solid transparent;
        transition: border-color 0.25s ease, background-color 0.25s ease;
    }
    .news-item:hover {
        background-color: rgba(12, 13, 18, 0.78);
        border-color: rgba(var(--amb-rgb, 56, 189, 248), 0.28);
    }
    .news-head {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 14px;
    }
    .news-title {
        color: #f4f4f5;
        font-size: 0.9rem;
        font-weight: 500;
        line-height: 1.4;
    }
    .news-score {
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 0.78rem;
        white-space: nowrap;
        font-variant-numeric: tabular-nums;
    }
    .news-meta {
        color: #71717a;
        font-size: 0.76rem;
        margin-top: 3px;
    }
    .tag-pos { color: #22c55e; font-weight: 600; }
    .tag-neg { color: #ef4444; font-weight: 600; }
    .tag-neu { color: #eab308; font-weight: 600; }

    /* Quiet disclaimer line */
    .disclaimer-line {
        font-size: 0.77rem;
        color: #71717a;
        margin-top: 10px;
        padding-top: 8px;
    }

    /* Borderless buttons, expanders, and tables that highlight on hover */
    .stButton > button,
    [data-testid="stDownloadButton"] > button {
        background-color: rgba(20, 22, 29, 0.78);
        color: #f4f4f5 !important;
        border: 1px solid transparent;
        border-radius: 8px;
        font-size: 0.84rem;
        font-weight: 500;
        padding: 0.45rem 0.9rem;
        transition: background-color 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
    }
    .stButton > button:hover,
    [data-testid="stDownloadButton"] > button:hover {
        background-color: rgba(28, 32, 42, 0.95);
        border-color: rgba(var(--amb-rgb, 56, 189, 248), 0.45);
        box-shadow: 0 0 18px -5px rgba(var(--amb-rgb, 56, 189, 248), 0.45);
        color: #ffffff !important;
    }
    [data-testid="stExpander"] details {
        border: 1px solid transparent !important;
        border-radius: 8px !important;
        background-color: rgba(12, 13, 18, 0.65) !important;
        transition: border-color 0.25s ease, box-shadow 0.25s ease;
    }
    [data-testid="stExpander"] details:hover {
        border-color: rgba(var(--amb-rgb, 56, 189, 248), 0.30) !important;
        box-shadow: 0 0 24px -10px rgba(var(--amb-rgb, 56, 189, 248), 0.28);
    }
    [data-testid="stDataFrame"] {
        border: 1px solid transparent;
        border-radius: 8px;
        overflow: hidden;
        transition: border-color 0.25s ease, box-shadow 0.25s ease;
    }
    [data-testid="stDataFrame"]:hover {
        border-color: rgba(var(--amb-rgb, 56, 189, 248), 0.28);
        box-shadow: 0 0 24px -10px rgba(var(--amb-rgb, 56, 189, 248), 0.25);
    }

    /* Footer */
    .footer {
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: none;
        font-size: 0.78rem;
        color: #71717a;
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =====================================================
# CACHING
# =====================================================

@st.cache_data(ttl=900, show_spinner=False)
def cached_fetch_market(symbol: str, start: date, end: date):
    return fetch_market_data_yf(symbol, start, end)


@st.cache_data(ttl=900, show_spinner=False)
def cached_fetch_news(symbol: str):
    return fetch_news_data_yf(symbol)


@st.cache_resource(show_spinner=False)
def cached_train_models(
    model_df_records: tuple,
    model_df_cols: tuple,
    price_features: tuple,
    hybrid_features: tuple,
    sequence_length: int,
    train_ratio: float,
    val_ratio: float,
    lstm_units: int,
    dropout: float,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    use_early_stopping: bool,
    signal_threshold_pct: float,
) -> Dict[str, Any]:
    df = pd.DataFrame(list(model_df_records), columns=list(model_df_cols))
    return run_comparative_modelling(
        model_df=df,
        price_features=list(price_features),
        hybrid_features=list(hybrid_features),
        sequence_length=sequence_length,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        lstm_units=lstm_units,
        dropout=dropout,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        use_early_stopping=use_early_stopping,
        signal_threshold_pct=signal_threshold_pct,
    )


def _cur(currency: str) -> str:
    return {"USD": "$", "INR": "₹", "EUR": "€", "GBP": "£"}.get(currency.upper(), f"{currency} ")


def _chart_header(title: str, subtitle: str = "") -> None:
    st.markdown(f"<div class='chart-title'>{title}</div>", unsafe_allow_html=True)
    if subtitle:
        st.markdown(f"<div class='chart-sub'>{subtitle}</div>", unsafe_allow_html=True)


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.markdown("<div class='sb-brand'>StockVision</div>", unsafe_allow_html=True)
st.sidebar.markdown("<div class='sb-sub'>Price &amp; sentiment forecasting</div>", unsafe_allow_html=True)

st.sidebar.markdown("<div class='sb-section'>Market Data</div>", unsafe_allow_html=True)
data_source_mode = st.sidebar.radio(
    "Source",
    ["Yahoo Finance (live)", "Local CSV"],
    index=0,
)

uploaded_market_file = None
if data_source_mode.startswith("Yahoo"):
    ticker_choices = list(SUPPORTED_TICKERS.keys()) + ["Custom ticker..."]
    selected_option = st.sidebar.selectbox(
        "Ticker",
        ticker_choices,
        index=0,
        format_func=lambda s: f"{s}  ({SUPPORTED_TICKERS[s]})" if s in SUPPORTED_TICKERS else s,
    )
    if selected_option == "Custom ticker...":
        symbol = st.sidebar.text_input("Symbol (e.g. RELIANCE.NS, ^NSEI, AMD)", value="AAPL").strip().upper()
    else:
        symbol = selected_option
    start_date = st.sidebar.date_input("Start date", value=date.today() - timedelta(days=540))
    end_date = st.sidebar.date_input("End date", value=date.today())
else:
    uploaded_market_file = st.sidebar.file_uploader("OHLCV CSV file", type=["csv"])
    symbol = st.sidebar.text_input("Symbol label", value="CUSTOM").strip().upper() or "CUSTOM"
    start_date = date.today() - timedelta(days=365)
    end_date = date.today()

st.sidebar.markdown("<div class='sb-section'>News &amp; Sentiment</div>", unsafe_allow_html=True)
text_source_mode = st.sidebar.radio(
    "Text feed",
    ["Yahoo Finance news", "Local CSV", "Sample posts (demo)"],
    index=0,
)
uploaded_news_file = None
if text_source_mode == "Local CSV":
    uploaded_news_file = st.sidebar.file_uploader("News CSV (date, text)", type=["csv"])

sentiment_method = st.sidebar.selectbox(
    "Sentiment model",
    ["VADER (Lexicon-Based)", "Naive Bayes (TF-IDF Baseline)"],
    index=0,
)
sentiment_threshold = st.sidebar.slider("Polarity threshold (±)", 0.05, 0.30, 0.05, 0.05)

default_tz = "Asia/Kolkata" if symbol.endswith((".NS", ".BO", "^NSEI", "^BSESN")) else "America/New_York"
default_close_hr = 15 if default_tz == "Asia/Kolkata" else 16
default_close_min = 30 if default_tz == "Asia/Kolkata" else 0

with st.sidebar.expander("Alignment cutoff", expanded=False):
    market_tz = st.selectbox(
        "Exchange timezone",
        ["America/New_York", "Asia/Kolkata", "UTC"],
        index=["America/New_York", "Asia/Kolkata", "UTC"].index(default_tz),
    )
    cutoff_label = st.text_input("Market close (HH:MM)", value=f"{default_close_hr:02d}:{default_close_min:02d}")

try:
    close_hour, close_minute = [int(x) for x in cutoff_label.split(":")]
    if not (0 <= close_hour <= 23 and 0 <= close_minute <= 59):
        raise ValueError
except Exception:
    close_hour, close_minute = default_close_hr, default_close_min

st.sidebar.markdown("<div class='sb-section'>Model</div>", unsafe_allow_html=True)
use_technical_indicators = st.sidebar.checkbox("Include OHLCV & technical indicators", value=True)
sequence_length = st.sidebar.slider("Window length (days)", 10, 60, 30, 5)
epochs = st.sidebar.slider("Max epochs", 5, 100, 30, 5)

with st.sidebar.expander("Advanced hyperparameters", expanded=False):
    lstm_units = st.selectbox("LSTM units", [32, 50, 64, 96], index=1)
    dropout = st.slider("Dropout", 0.0, 0.5, 0.2, 0.05)
    batch_size = st.selectbox("Batch size", [8, 16, 32], index=1)
    use_early_stopping = st.checkbox("Early stopping (val_loss)", value=True)
    train_pct = st.slider("Train split (%)", 60, 80, 70, 5)
    val_pct = st.slider("Val split (%)", 10, 20, 15, 5)
    signal_threshold_pct = st.slider("Signal deadband (±%)", 0.2, 3.0, 0.5, 0.1)
    ambient_mode = st.checkbox("Ambient background glow", value=True)

if train_pct + val_pct >= 95:
    val_pct = max(5, 90 - train_pct)
train_ratio = train_pct / 100.0
val_ratio = val_pct / 100.0

st.sidebar.write("")
if st.sidebar.button("Refresh data & retrain", width="stretch"):
    st.cache_data.clear()
    st.cache_resource.clear()
    st.rerun()


# =====================================================
# VALIDATION & PIPELINE EXECUTION
# =====================================================

if not symbol:
    st.error("Enter a valid ticker symbol in the sidebar.")
    st.stop()
if data_source_mode.startswith("Yahoo") and start_date >= end_date:
    st.error("End date must be later than start date.")
    st.stop()

with st.spinner("Loading market and news data..."):
    if data_source_mode.startswith("Yahoo"):
        raw_market_df, market_meta = cached_fetch_market(symbol, start_date, end_date)
    else:
        if uploaded_market_file is None:
            st.info("Upload an OHLCV CSV file in the sidebar to begin, or switch back to Yahoo Finance.")
            st.stop()
        raw_market_df, market_meta = load_market_data_csv(uploaded_market_file, symbol_label=symbol)

    if raw_market_df.empty:
        st.error(market_meta.get("error", "Unable to retrieve market data."))
        st.stop()

    market_df, market_prep = preprocess_market_data(raw_market_df)
    min_needed = sequence_length + (30 if use_technical_indicators else 15)
    if len(market_df) < min_needed:
        st.error(
            f"Only {len(market_df)} clean trading days found; need at least {min_needed} "
            f"for indicators and a {sequence_length}-day window."
        )
        st.stop()

    if text_source_mode == "Yahoo Finance news":
        raw_text_df, text_meta = cached_fetch_news(symbol)
    elif text_source_mode == "Local CSV":
        if uploaded_news_file is not None:
            raw_text_df, text_meta = load_news_data_csv(uploaded_news_file, symbol=symbol)
        else:
            raw_text_df = pd.DataFrame()
            text_meta = {
                "source": "Local CSV (none uploaded)",
                "data_mode": "Local CSV",
                "raw_records": 0,
                "error": "No CSV uploaded yet; sentiment features default to 0.",
            }
    else:
        raw_text_df, text_meta = generate_sample_news_demo(market_df["Date"], symbol)

    clean_text_df, text_prep = preprocess_text_data(raw_text_df)
    sentiment_df, daily_sentiment_df, sent_summary = score_and_align_sentiment(
        clean_text_df=clean_text_df,
        trading_dates=market_df["Date"],
        method=sentiment_method,
        threshold=sentiment_threshold,
        market_tz=market_tz,
        close_hour=close_hour,
        close_minute=close_minute,
    )
    model_df, price_features, hybrid_features, feat_summary = build_hybrid_dataset(
        market_df=market_df,
        daily_sentiment_df=daily_sentiment_df,
        use_technical_indicators=use_technical_indicators,
    )

currency = market_meta.get("currency", "USD")
cur_sym = _cur(currency)
company_display = market_meta.get("company_name", symbol)

try:
    with st.spinner("Training Hybrid LSTM, Price-Only LSTM, Random Forest, and Naive baseline..."):
        model_result = cached_train_models(
            model_df_records=tuple(model_df.itertuples(index=False, name=None)),
            model_df_cols=tuple(model_df.columns.tolist()),
            price_features=tuple(price_features),
            hybrid_features=tuple(hybrid_features),
            sequence_length=sequence_length,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            lstm_units=lstm_units,
            dropout=dropout,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=0.001,
            use_early_stopping=use_early_stopping,
            signal_threshold_pct=signal_threshold_pct,
        )
except Exception as exc:
    st.error(f"Model training failed: {exc}")
    st.stop()

eval_result = evaluate_all_models(model_result["predictions_df"])
metrics_df = eval_result["metrics_df"]
hybrid_row = metrics_df[metrics_df["Model"] == "Hybrid LSTM"].iloc[0]
naive_row = metrics_df[metrics_df["Model"] == "Naive Baseline"].iloc[0]
next_day = model_result["next_day"]

latest_close = float(market_df["Close"].iloc[-1])
prev_close = float(market_df["Close"].iloc[-2]) if len(market_df) >= 2 else latest_close
daily_delta = latest_close - prev_close
daily_delta_pct = (daily_delta / prev_close) * 100.0 if prev_close else 0.0
delta_cls = "hdr-delta-up" if daily_delta >= 0 else "hdr-delta-down"
sign_char = "+" if daily_delta >= 0 else ""

# Dynamic YouTube-style ambient colors matched to market & sentiment mood
if daily_delta >= 0 and sent_summary["avg_sentiment"] >= 0:
    amb_rgb, amb_sec = "34, 197, 94", "56, 189, 248"
elif daily_delta < 0:
    amb_rgb, amb_sec = "239, 68, 68", "56, 189, 248"
else:
    amb_rgb, amb_sec = "56, 189, 248", "45, 212, 191"

if ambient_mode:
    st.markdown(
        f"""
        <style>
        .stApp {{
            --amb-rgb: {amb_rgb};
            --amb-sec: {amb_sec};
            --amb-alpha: 0.11;
            --amb-sec-alpha: 0.08;
            --amb-card-alpha: 0.16;
            --amb-card-hover: 0.32;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
        <style>
        .stApp {
            --amb-alpha: 0;
            --amb-sec-alpha: 0;
            --amb-card-alpha: 0;
            --amb-card-hover: 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# =====================================================
# HEADER (Quiet financial-terminal style)
# =====================================================

st.markdown(
    f"""
    <div class="brand-hero">
        <div class="brand-title">StockVision AI</div>
        <div class="brand-sub">Stock Price Prediction Using Sentimental Analysis</div>
    </div>
    <div class="hdr-wrap">
        <div>
            <div class="hdr-ticker-row">
                <span class="hdr-symbol">{symbol}</span>
                <span class="hdr-company">{company_display}</span>
            </div>
            <div class="hdr-meta">
                {market_prep['start_date']} to {market_prep['end_date']}
                &nbsp;·&nbsp; Market: <span>{market_meta.get('data_mode')}</span>
                &nbsp;·&nbsp; Text: <span>{text_meta.get('data_mode')}</span>
                &nbsp;·&nbsp; {currency}
            </div>
        </div>
        <div class="hdr-price-block">
            <div class="hdr-price">{cur_sym}{latest_close:,.2f}</div>
            <div class="{delta_cls}">{sign_char}{daily_delta:.2f} ({sign_char}{daily_delta_pct:.2f}%)</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# =====================================================
# COMPACT SUMMARY STRIP (5 evenly spaced cells, zero truncation)
# =====================================================

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric(
    "Next-day forecast (t+1)",
    f"{cur_sym}{next_day['Hybrid LSTM']:.2f}",
    f"{next_day['expected_change_pct']:+.2f}% vs close",
)
m2.metric("Hybrid LSTM MAE", f"{cur_sym}{hybrid_row['MAE']:.2f}")
m3.metric("Naive baseline MAE", f"{cur_sym}{naive_row['MAE']:.2f}")
m4.metric("Directional accuracy", f"{hybrid_row['Accuracy (%)']:.1f}%")
m5.metric("Avg sentiment", f"{sent_summary['avg_sentiment']:+.3f}", f"{sent_summary['total_scored']} texts")

st.write("")


# =====================================================
# TABS
# =====================================================

tab_overview, tab_sentiment, tab_data, tab_models, tab_report = st.tabs(
    ["Overview", "Sentiment", "Dataset", "Models & Forecast", "Report & Notes"]
)


# -----------------------------------------------------
# TAB 1: OVERVIEW
# -----------------------------------------------------
with tab_overview:
    _chart_header(
        f"{symbol} price, moving averages, and volume",
        f"Daily OHLC candlesticks with SMA(10), SMA(20), and EMA(12) · {len(model_df)} trading sessions",
    )
    st.plotly_chart(
        plot_candlestick_technicals(model_df, symbol, currency=currency),
        width="stretch",
    )

    if use_technical_indicators:
        _chart_header(
            "Momentum indicators",
            "RSI(14) with 30/70 reference lines and MACD(12, 26, 9)",
        )
        st.plotly_chart(plot_rsi_macd(model_df, symbol), width="stretch")

    o1, o2, o3, o4 = st.columns(4)
    o1.metric("Period high", f"{cur_sym}{market_df['High'].max():.2f}")
    o2.metric("Period low", f"{cur_sym}{market_df['Low'].min():.2f}")
    o3.metric("Average close", f"{cur_sym}{market_df['Close'].mean():.2f}")
    o4.metric("Trading days", f"{len(market_df)}")

    with st.expander("Data provenance and numerical cleaning log", expanded=False):
        left, right = st.columns(2)
        with left:
            st.caption("Market source metadata")
            st.json(market_meta)
        with right:
            st.caption("Preprocessing summary")
            st.json(market_prep)


# -----------------------------------------------------
# TAB 2: SENTIMENT
# -----------------------------------------------------
with tab_sentiment:
    if text_meta.get("error"):
        st.warning(text_meta["error"])

    if sentiment_df.empty:
        st.info(
            "No dated text records are available for this ticker and source. "
            "Upload a CSV or switch Text feed to 'Sample posts (demo)' in the sidebar to inspect sentiment charts."
        )
    else:
        if text_meta.get("data_mode") == "Sample / Demo":
            st.caption("Note: showing synthetic sample posts generated for educational demonstration, not live news.")

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Positive", f"{sent_summary['positive_pct']}%")
        s2.metric("Neutral", f"{sent_summary['neutral_pct']}%")
        s3.metric("Negative", f"{sent_summary['negative_pct']}%")
        s4.metric("Matched days", f"{sent_summary['matched_trading_days']}")

        left, right = st.columns([1.65, 1])
        with left:
            _chart_header(
                "Daily sentiment score",
                f"{sent_summary['method']} · threshold ±{sent_summary['threshold']:.2f}",
            )
            st.plotly_chart(
                plot_sentiment_trend(sentiment_df, symbol, threshold=sentiment_threshold),
                width="stretch",
            )
        with right:
            _chart_header("Class distribution", f"{sent_summary['total_scored']} deduplicated items")
            st.plotly_chart(plot_sentiment_distribution(sentiment_df), width="stretch")

        st.markdown("<div class='section-head'>Timestamp alignment</div>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='section-note'>Cutoff: {sent_summary['cutoff_time']}. Items published at or after "
            "market close roll forward to the next trading session to prevent look-ahead bias.</div>",
            unsafe_allow_html=True,
        )
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Same-day (pre-close)", sent_summary["aligned_same_day"])
        a2.metric("Shifted next day", sent_summary["shifted_next_day"])
        a3.metric("Rolled (weekend/holiday)", sent_summary["rolled_weekend_holiday"])
        a4.metric("Post-dataset / outside", sent_summary["outside_range_or_post_latest"])

        st.markdown("<div class='section-head'>Scored headlines</div>", unsafe_allow_html=True)
        shown_df = sentiment_df.sort_values("published_utc", ascending=False).head(50)
        items_html = []
        for row in shown_df.itertuples(index=False):
            tag_cls = "tag-pos" if row.Sentiment == "Positive" else "tag-neg" if row.Sentiment == "Negative" else "tag-neu"
            aligned_txt = (
                str(row.Aligned_Date)
                if pd.notna(row.Aligned_Date) and row.Aligned_Date is not None
                else "after latest close"
            )
            items_html.append(
                f"""
                <div class="news-item">
                    <div class="news-head">
                        <span class="news-title">{row.cleaned_text}</span>
                        <span class="news-score {tag_cls}">{row.Sentiment} {row.Sentiment_Score:+.3f}</span>
                    </div>
                    <div class="news-meta">
                        {row.source} &middot; {row.Published_Local} &middot; aligned: {aligned_txt} ({row.Alignment_Status})
                    </div>
                </div>
                """
            )
        st.markdown("".join(items_html), unsafe_allow_html=True)

        with st.expander("Text preprocessing preview (raw, cleaned, negation-safe tokens)", expanded=False):
            st.json(text_prep)
            preview_cols = ["source", "raw_text", "cleaned_text", "token_str", "Sentiment", "Sentiment_Score", "Discrete_Polarity"]
            st.dataframe(
                sentiment_df[[c for c in preview_cols if c in sentiment_df.columns]].head(25),
                width="stretch",
                hide_index=True,
            )
            st.caption("Stop-word removal preserves negation words (not, no, nor, never, without).")

    st.caption(
        "Model note: supports VADER (lexicon) and Naive Bayes (TF-IDF baseline). "
        "Transformer-based sentiment (BERT / FinBERT) is listed as future work in the project report."
    )


# -----------------------------------------------------
# TAB 3: DATASET
# -----------------------------------------------------
with tab_data:
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Rows in model", feat_summary["final_model_rows"])
    d2.metric("Warm-up dropped", feat_summary["warmup_rows_dropped"])
    d3.metric("Hybrid features", len(feat_summary["hybrid_features"]))
    d4.metric("News coverage", f"{feat_summary['news_coverage_pct']}%", f"{feat_summary['matched_news_days']} days")

    _chart_header(
        "Close price vs. aligned sentiment",
        "Zero sentiment with Sentiment_Available = 0 means no matched news, not necessarily neutral news.",
    )
    st.plotly_chart(
        plot_price_sentiment_overlay(model_df, symbol, currency=currency),
        width="stretch",
    )

    display_cols = [
        c for c in [
            "Date", "Open", "High", "Low", "Close", "Volume",
            "SMA_10", "SMA_20", "EMA_12", "RSI_14", "MACD", "Volatility_10",
            "Sentiment_Score", "Positive_Count", "Neutral_Count", "Negative_Count",
            "News_Count", "Sentiment_Available",
        ] if c in model_df.columns
    ]
    st.dataframe(model_df[display_cols].sort_values("Date", ascending=False), width="stretch", hide_index=True)

    st.download_button(
        label="Export hybrid dataset (CSV)",
        data=model_df[display_cols].to_csv(index=False).encode("utf-8"),
        file_name=f"{symbol}_hybrid_dataset.csv",
        mime="text/csv",
    )


# -----------------------------------------------------
# TAB 4: MODELS & FORECAST
# -----------------------------------------------------
with tab_models:
    sp = model_result["splits"]
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Train samples", sp["train_samples"], f"{int(sp['train_ratio']*100)}%")
    p2.metric("Validation samples", sp["val_samples"], f"{int(sp['val_ratio']*100)}%")
    p3.metric("Test samples", sp["test_samples"], f"{int(round(sp['test_ratio']*100))}%")
    p4.metric("LSTM parameters", f"{model_result['hybrid_param_count']:,}")

    st.caption(
        f"Chronological split (shuffle=False, scaler fit on train only) — "
        f"Train: {sp['train_date_range']} | Val: {sp['val_date_range']} | Test: {sp['test_date_range']}"
    )

    _chart_header(
        f"{symbol} actual vs. predicted (test set)",
        "Out-of-sample comparison across Hybrid LSTM, Price-Only LSTM, Random Forest, and Naive baseline",
    )
    st.plotly_chart(
        plot_actual_vs_predicted(model_result["predictions_df"], symbol, currency=currency),
        width="stretch",
    )

    left, right = st.columns([1.15, 1])
    with left:
        _chart_header("Training and validation loss", "Mean squared error on scaled target")
        st.plotly_chart(plot_training_loss(model_result["history"]), width="stretch")
    with right:
        _chart_header("Error comparison", "MAE and RMSE on original price scale (lower is better)")
        st.plotly_chart(plot_model_error_comparison(metrics_df), width="stretch")

    st.markdown("<div class='section-head'>Evaluation metrics</div>", unsafe_allow_html=True)
    st.dataframe(
        metrics_df.style.format(
            {
                "MAE": "{:.4f}",
                "MSE": "{:.4f}",
                "RMSE": "{:.4f}",
                "MAPE (%)": "{:.2f}%",
                "Accuracy (%)": "{:.1f}%",
                "Precision (%)": "{:.1f}%",
                "Recall (%)": "{:.1f}%",
                "F1-Score (%)": "{:.1f}%",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    st.markdown("<div class='section-head'>Sentiment ablation (Hybrid vs. Price-Only LSTM)</div>", unsafe_allow_html=True)
    if eval_result["sentiment_improved"] is True:
        st.success(eval_result["sentiment_verdict"])
    elif eval_result["sentiment_improved"] is False:
        st.warning(eval_result["sentiment_verdict"])
    else:
        st.info(eval_result["sentiment_verdict"])

    if not eval_result["hybrid_beats_naive"]:
        st.caption(
            f"Lowest MAE on this split: {eval_result['best_model_by_mae']}. "
            "Daily stock prices are strongly autocorrelated, so naive carry-forward is a tough benchmark on small samples."
        )

    _chart_header("Hybrid LSTM test residuals", "Actual minus predicted close price over the unseen window")
    st.plotly_chart(
        plot_residuals(model_result["predictions_df"]["Date"], eval_result["residuals"], currency=currency),
        width="stretch",
    )
    rstats = eval_result["residual_stats"]
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Mean residual", f"{cur_sym}{rstats['Mean Residual']:+.2f}")
    r2.metric("Std dev", f"{cur_sym}{rstats['Std Residual']:.2f}")
    r3.metric("Within ±2%", f"{rstats['Within ±2% Band (%)']:.1f}%")
    r4.metric("Max |error|", f"{cur_sym}{max(abs(rstats['Max Overestimation']), abs(rstats['Max Underestimation'])):.2f}")

    st.markdown("<div class='section-head'>Next-day estimate (t+1)</div>", unsafe_allow_html=True)
    f1, f2, f3, f4, f5 = st.columns(5)
    f1.metric("Last close", f"{cur_sym}{next_day['last_close']:.2f}")
    f2.metric("Hybrid LSTM", f"{cur_sym}{next_day['Hybrid LSTM']:.2f}", f"{next_day['expected_change_pct']:+.2f}%")
    f3.metric("Price-only LSTM", f"{cur_sym}{next_day['Price-Only LSTM']:.2f}")
    f4.metric("Random forest", f"{cur_sym}{next_day['Random Forest']:.2f}")
    sig = next_day["signal"]
    sig_cls = "c-green" if sig == "BUY" else "c-red" if sig == "SELL" else "c-amber"
    with f5:
        st.markdown(
            f"""
            <div class="sig-box">
                <div class="sig-label">Model signal</div>
                <div class="sig-value {sig_cls}">{sig}</div>
                <div class="sig-sub">Deadband ±{next_day['signal_threshold_pct']:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.expander("LSTM architecture details", expanded=False):
        st.markdown(
            f"- Architecture: `{model_result['config']['architecture']}`\n"
            f"- Input shape: `({sequence_length}, {len(hybrid_features)})`\n"
            f"- Gates: forget (retains/discards prior cell state), input (writes new signal), output (exposes hidden state)\n"
            f"- Epochs run: Hybrid `{model_result['epochs_ran']['hybrid']}/{epochs}`, Price-only `{model_result['epochs_ran']['price_only']}/{epochs}`"
        )


# -----------------------------------------------------
# TAB 5: REPORT & NOTES
# -----------------------------------------------------
with tab_report:
    st.markdown("<div class='section-head'>Requirement traceability matrix</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='section-note'>Live status for functional requirements FR-1 through FR-10 (Report Section 3.9).</div>",
        unsafe_allow_html=True,
    )
    rtm_df = build_requirement_traceability_matrix(
        market_meta=market_meta,
        market_prep=market_prep,
        text_meta=text_meta,
        text_prep=text_prep,
        sent_summary=sent_summary,
        feat_summary=feat_summary,
        model_result=model_result,
        eval_result=eval_result,
    )
    st.dataframe(rtm_df, width="stretch", hide_index=True)

    st.markdown("<div class='section-head'>Experiment configuration</div>", unsafe_allow_html=True)
    exp_config = {
        "symbol": symbol,
        "market_source": market_meta.get("source"),
        "text_source": text_meta.get("source"),
        "period_cleaned": f"{market_prep['start_date']} to {market_prep['end_date']}",
        "sentiment_engine": sent_summary["method"],
        "sentiment_threshold": sent_summary["threshold"],
        "alignment_cutoff": sent_summary.get("cutoff_time"),
        **model_result["config"],
        "splits": model_result["splits"],
    }
    st.json(exp_config)

    with st.expander("Leakage safeguards, limitations, and future work", expanded=True):
        st.markdown(
            """
            - **Data leakage:** `MinMaxScaler` is fit strictly on the chronological training split; val and test splits are transformed using train parameters only.
            - **Look-ahead bias:** News timestamps convert to exchange local time; post-close and weekend/holiday items roll forward to the next trading day.
            - **Overfitting:** Dropout layers, separate chronological validation split, and optional `EarlyStopping(patience=8, restore_best_weights=True)`.
            - **Limitations:** Live Yahoo Finance news returns only ~10 recent headlines, so longer historical windows have sparse sentiment coverage. Short-horizon equity prices are noisy and non-stationary.
            - **Future work:** Pretrained financial transformers (FinBERT / BERT), historical news archives, and multi-stock / multi-step experiments.
            """
        )

st.markdown(
    """
    <div class="disclaimer-line">
        Educational prototype only. Outputs are statistical model estimates and do not constitute financial advice or automated trading signals.
    </div>
    <div class="footer">
        <span>StockVision AI &mdash; Stock Price Prediction Using Sentimental Analysis</span>
        <span>Dept. of CSE (AI &amp; ML), EPCET &middot; VTU (2026&ndash;27)</span>
    </div>
    """,
    unsafe_allow_html=True,
)
