"""Stage 1: Data Collection Layer (Report Sections 3.2, 3.6, 4.1.1, 4.2A, 5.3)."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import yfinance as yf


SUPPORTED_TICKERS: Dict[str, str] = {
    "AAPL": "Apple Inc.",
    "GOOGL": "Alphabet Inc.",
    "MSFT": "Microsoft Corp.",
    "NVDA": "NVIDIA Corp.",
    "AMZN": "Amazon.com Inc.",
    "TSLA": "Tesla Inc.",
    "META": "Meta Platforms Inc.",
    "JPM": "JPMorgan Chase & Co.",
    "RELIANCE.NS": "Reliance Industries (NSE)",
    "TCS.NS": "Tata Consultancy Services (NSE)",
    "INFY.NS": "Infosys Ltd. (NSE)",
}

REQUIRED_OHLCV_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]


def _flatten_yf_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten MultiIndex columns returned by recent yfinance versions."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [col[0] for col in df.columns]
    return df


def fetch_market_data_yf(
    symbol: str,
    start_date: date,
    end_date: date,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Fetch historical daily OHLCV market data from Yahoo Finance via yfinance."""
    symbol = symbol.strip().upper()
    retrieval_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    raw = yf.download(
        symbol,
        start=start_date,
        end=end_date + timedelta(days=1),
        auto_adjust=False,
        progress=False,
    )

    if raw is None or raw.empty:
        return pd.DataFrame(), {
            "source": "Yahoo Finance API (yfinance)",
            "data_mode": "Live API",
            "symbol": symbol,
            "error": f"No market data returned for '{symbol}'.",
        }

    df = _flatten_yf_columns(raw).reset_index()

    if "Date" not in df.columns and "Datetime" in df.columns:
        df = df.rename(columns={"Datetime": "Date"})

    if "Adj Close" not in df.columns and "Close" in df.columns:
        df["Adj Close"] = df["Close"]

    keep_cols = [c for c in ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"] if c in df.columns]
    df = df[keep_cols].copy()

    # Fetch lightweight ticker metadata if permitted/available
    exchange = "N/A"
    currency = "USD" if not symbol.endswith((".NS", ".BO")) else "INR"
    company_name = SUPPORTED_TICKERS.get(symbol, symbol)
    try:
        fast_info = yf.Ticker(symbol).fast_info
        if fast_info is not None:
            currency = getattr(fast_info, "currency", None) or currency
            exchange = getattr(fast_info, "exchange", None) or exchange
    except Exception:
        pass

    metadata: Dict[str, Any] = {
        "source": "Yahoo Finance API (yfinance)",
        "data_mode": "Live API",
        "symbol": symbol,
        "company_name": company_name,
        "exchange": exchange,
        "currency": currency,
        "frequency": "Daily (1d)",
        "adjustment_policy": "Unadjusted OHLC with separate Adj Close (auto_adjust=False)",
        "period_requested": f"{start_date} to {end_date}",
        "retrieved_at": retrieval_ts,
        "raw_rows": int(len(df)),
    }
    return df, metadata


def load_market_data_csv(
    uploaded_file: Any,
    symbol_label: str = "LOCAL_CSV",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load and validate locally uploaded OHLCV CSV market data."""
    retrieval_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    df = pd.read_csv(uploaded_file)

    col_map = {}
    for col in df.columns:
        norm = col.strip().lower().replace("_", " ")
        if norm in ("date", "timestamp", "datetime"):
            col_map[col] = "Date"
        elif norm == "open":
            col_map[col] = "Open"
        elif norm == "high":
            col_map[col] = "High"
        elif norm == "low":
            col_map[col] = "Low"
        elif norm in ("close", "closing price"):
            col_map[col] = "Close"
        elif norm in ("adj close", "adjusted close"):
            col_map[col] = "Adj Close"
        elif norm in ("volume", "vol"):
            col_map[col] = "Volume"

    df = df.rename(columns=col_map)
    missing = [c for c in ["Date", "Close"] if c not in df.columns]
    if missing:
        return pd.DataFrame(), {
            "source": "Local CSV Upload",
            "data_mode": "Local CSV",
            "symbol": symbol_label,
            "error": f"Uploaded market CSV is missing required column(s): {', '.join(missing)}.",
        }

    # Fill optional OHLCV columns if CSV only provides Date/Close
    for col in ("Open", "High", "Low", "Adj Close"):
        if col not in df.columns:
            df[col] = df["Close"]
    if "Volume" not in df.columns:
        df["Volume"] = 0.0

    df = df[["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]].copy()
    metadata: Dict[str, Any] = {
        "source": f"Local CSV ({getattr(uploaded_file, 'name', 'uploaded.csv')})",
        "data_mode": "Local CSV",
        "symbol": symbol_label.strip().upper() or "LOCAL_CSV",
        "company_name": SUPPORTED_TICKERS.get(symbol_label.strip().upper(), symbol_label),
        "exchange": "Local File",
        "currency": "USD" if not symbol_label.upper().endswith((".NS", ".BO")) else "INR",
        "frequency": "Daily (inferred)",
        "adjustment_policy": "As provided in uploaded CSV",
        "period_requested": "Full CSV range",
        "retrieved_at": retrieval_ts,
        "raw_rows": int(len(df)),
    }
    return df, metadata


def fetch_news_data_yf(symbol: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Fetch financial news records from Yahoo Finance for the given ticker."""
    symbol = symbol.strip().upper()
    retrieval_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    records: List[Dict[str, Any]] = []
    error_msg = None

    try:
        raw_news = yf.Ticker(symbol).news or []
        for idx, item in enumerate(raw_news):
            if not isinstance(item, dict):
                continue
            content = item.get("content") if isinstance(item.get("content"), dict) else {}

            title = content.get("title") or item.get("title") or ""
            summary = content.get("summary") or item.get("summary") or ""
            published = (
                content.get("pubDate")
                or content.get("displayTime")
                or item.get("providerPublishTime")
            )

            provider_obj = content.get("provider") if isinstance(content.get("provider"), dict) else {}
            source_name = (
                provider_obj.get("displayName")
                or item.get("publisher")
                or "Yahoo Finance"
            )

            canonical_obj = content.get("canonicalUrl") if isinstance(content.get("canonicalUrl"), dict) else {}
            url = canonical_obj.get("url") or item.get("link") or ""

            text_id = content.get("id") or item.get("uuid") or f"{symbol}-news-{idx}"

            records.append(
                {
                    "text_id": str(text_id),
                    "symbol": symbol,
                    "raw_text": str(title).strip(),
                    "summary": str(summary).strip(),
                    "source": str(source_name).strip(),
                    "published_raw": published,
                    "url": str(url).strip(),
                }
            )
    except Exception as exc:
        error_msg = str(exc)

    df = pd.DataFrame(records)
    metadata: Dict[str, Any] = {
        "source": "Yahoo Finance News Feed (yfinance)",
        "data_mode": "Live API",
        "symbol": symbol,
        "retrieved_at": retrieval_ts,
        "raw_records": int(len(df)),
        "error": error_msg,
    }
    return df, metadata


def load_news_data_csv(
    uploaded_file: Any,
    symbol: str = "LOCAL_CSV",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load locally uploaded financial news/posts CSV.

    Accepts flexible column names: date/timestamp/pubDate, text/headline/title,
    source/publisher, optional label (for supervised Naive Bayes training/eval).
    """
    retrieval_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    df = pd.read_csv(uploaded_file)

    col_map = {}
    for col in df.columns:
        norm = col.strip().lower().replace("_", " ")
        if norm in ("date", "timestamp", "datetime", "pubdate", "published", "published at"):
            col_map[col] = "published_raw"
        elif norm in ("text", "headline", "title", "news headline", "message", "tweet", "content"):
            col_map[col] = "raw_text"
        elif norm in ("source", "publisher", "platform"):
            col_map[col] = "source"
        elif norm in ("symbol", "ticker"):
            col_map[col] = "symbol"
        elif norm in ("label", "sentiment", "true sentiment"):
            col_map[col] = "label"

    df = df.rename(columns=col_map)
    missing = [c for c in ["published_raw", "raw_text"] if c not in df.columns]
    if missing:
        return pd.DataFrame(), {
            "source": "Local CSV Upload",
            "data_mode": "Local CSV",
            "symbol": symbol,
            "error": (
                "Uploaded news CSV must contain date/timestamp and text/headline columns. "
                f"Missing: {', '.join(missing)}."
            ),
        }

    if "source" not in df.columns:
        df["source"] = "Local CSV"
    if "symbol" not in df.columns:
        df["symbol"] = symbol
    df["text_id"] = [f"{symbol}-csv-{i}" for i in range(len(df))]
    df["summary"] = ""
    df["url"] = ""

    keep_cols = ["text_id", "symbol", "raw_text", "summary", "source", "published_raw", "url"]
    if "label" in df.columns:
        keep_cols.append("label")

    df = df[keep_cols].copy()
    metadata: Dict[str, Any] = {
        "source": f"Local CSV ({getattr(uploaded_file, 'name', 'news.csv')})",
        "data_mode": "Local CSV",
        "symbol": symbol,
        "retrieved_at": retrieval_ts,
        "raw_records": int(len(df)),
        "error": None,
    }
    return df, metadata


def generate_sample_news_demo(
    trading_dates: pd.Series,
    symbol: str,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Generate clearly labelled synthetic/sample financial posts for educational demo.

    Only invoked when the user explicitly opts into 'Sample / Demo Mode'
    as permitted by Report Sections 1.9, 3.6.3, and 5.3.2.
    """
    symbol = symbol.strip().upper()
    dates = pd.to_datetime(trading_dates).sort_values().reset_index(drop=True)
    rng = np.random.default_rng(42)

    positive_templates = [
        f"{symbol} beats quarterly earnings estimates on strong revenue growth",
        f"Analysts upgrade ${symbol} citing expanding profit margins and demand",
        f"{symbol} announces new product launch with positive market outlook",
        f"Strong institutional buying lifts ${symbol} shares ahead of guidance",
        f"{symbol} reports record free cash flow and raises full-year forecast",
    ]
    neutral_templates = [
        f"{symbol} announces date for upcoming quarterly financial results",
        f"Trading sideways for ${symbol} as investors await macroeconomic data",
        f"${symbol} holds near key moving average level with normal volume",
        f"Market briefing: {symbol} schedules annual shareholder meeting",
        f"Sector update mentions {symbol} alongside industry peers",
    ]
    negative_templates = [
        f"Regulatory concerns weigh on ${symbol} shares in early trading",
        f"{symbol} faces supply chain pressure and softer quarterly guidance",
        f"Analysts downgrade ${symbol} amid rising costs and valuation risk",
        f"Broader tech selloff drags ${symbol} lower on high volume",
        f"{symbol} reports decline in operating margin compared with prior year",
    ]

    sample_rows: List[Dict[str, Any]] = []
    # Cover roughly every 3rd trading day for a clear multi-period sentiment curve
    selected_indices = np.linspace(0, len(dates) - 1, min(60, len(dates)), dtype=int)
    for k, idx in enumerate(sorted(set(selected_indices))):
        dt = dates.iloc[idx]
        bucket = rng.choice(["pos", "neu", "neg"], p=[0.38, 0.30, 0.32])
        if bucket == "pos":
            headline = str(rng.choice(positive_templates))
        elif bucket == "neu":
            headline = str(rng.choice(neutral_templates))
        else:
            headline = str(rng.choice(negative_templates))
        # Mix pre-close and post-close UTC timestamps to demonstrate temporal alignment
        hour_utc = int(rng.choice([13, 15, 18, 22]))
        ts = pd.Timestamp(dt).tz_localize("UTC") + pd.Timedelta(hours=hour_utc, minutes=int(rng.integers(0, 59)))
        sample_rows.append(
            {
                "text_id": f"{symbol}-demo-{k}",
                "symbol": symbol,
                "raw_text": headline,
                "summary": "Synthetic sample post generated for educational prototype demonstration.",
                "source": "Synthetic Demo Feed",
                "published_raw": ts.isoformat(),
                "url": "",
            }
        )

    df = pd.DataFrame(sample_rows)
    metadata: Dict[str, Any] = {
        "source": "Synthetic Sample Posts (Educational Demo Only)",
        "data_mode": "Sample / Demo",
        "symbol": symbol,
        "retrieved_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "raw_records": int(len(df)),
        "error": None,
    }
    return df, metadata
