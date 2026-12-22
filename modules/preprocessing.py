"""Stage 2: Data Preprocessing Layer (Report Sections 4.1.2, 4.2B, 5.4.1, 5.4.2)."""

from __future__ import annotations

import html
import re
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd


# Standard stop-words EXCLUDING negation words ("not", "no", "nor", "never", "without")
# per Report Section 5.4.2 (p. 68): stop-word removal must preserve financial negations.
NEGATION_SAFE_STOPWORDS: Set[str] = {
    "a", "an", "the", "and", "or", "but", "if", "while", "of", "at", "by", "for",
    "with", "about", "into", "through", "during", "before", "after", "above", "below",
    "to", "from", "up", "down", "in", "out", "on", "off", "over", "under", "again",
    "further", "then", "once", "here", "there", "when", "where", "why", "how", "all",
    "any", "both", "each", "few", "more", "most", "other", "some", "such", "own",
    "same", "so", "than", "too", "very", "s", "t", "can", "will", "just", "should",
    "now", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "its", "it", "this", "that", "these", "those", "as", "they",
    "their", "them", "we", "our", "you", "your", "he", "him", "his", "she", "her",
}


def preprocess_market_data(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean, validate, deduplicate, and chronologically sort OHLCV market data."""
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(), {"input_rows": 0, "output_rows": 0}

    df = raw_df.copy()
    input_rows = len(df)

    # Consistent Date conversion
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", utc=False)
    invalid_dates = int(df["Date"].isna().sum())
    df = df.dropna(subset=["Date"])
    df["Date"] = df["Date"].dt.date

    # Convert numeric attributes
    num_cols = [c for c in ["Open", "High", "Low", "Close", "Adj Close", "Volume"] if c in df.columns]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove duplicate trading dates (keep last observation)
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["Date"], keep="last")
    duplicates_removed = before_dedup - len(df)

    # Drop rows where Close is missing or non-positive
    missing_close = int(df["Close"].isna().sum() + (df["Close"] <= 0).sum())
    df = df[df["Close"].notna() & (df["Close"] > 0)].copy()

    # Forward-fill occasional missing Open/High/Low/Adj Close conservatively? Report warns
    # not to introduce artificial observations; drop incomplete price rows and count them.
    price_cols = [c for c in ["Open", "High", "Low", "Adj Close"] if c in df.columns]
    missing_other = int(df[price_cols].isna().any(axis=1).sum())
    df = df.dropna(subset=price_cols)

    if "Volume" in df.columns:
        missing_vol = int(df["Volume"].isna().sum())
        df["Volume"] = df["Volume"].fillna(0.0).clip(lower=0.0)
    else:
        missing_vol = 0

    # Chronological sorting (ascending)
    df = df.sort_values("Date", ascending=True).reset_index(drop=True)

    # Sanity audit: ensure Close floats cleanly
    for col in num_cols:
        df[col] = df[col].astype(float)

    report: Dict[str, Any] = {
        "input_rows": int(input_rows),
        "invalid_dates_removed": invalid_dates,
        "duplicates_removed": int(duplicates_removed),
        "missing_or_invalid_close_removed": missing_close,
        "incomplete_ohlc_removed": missing_other,
        "missing_volume_zeroed": missing_vol,
        "output_rows": int(len(df)),
        "start_date": str(df["Date"].min()) if not df.empty else "N/A",
        "end_date": str(df["Date"].max()) if not df.empty else "N/A",
        "chronologically_sorted": True,
    }
    return df, report


def clean_text_for_vader(text: str) -> str:
    """Light text cleaning that strips URLs/HTML/extra whitespace while keeping VADER cues."""
    if not isinstance(text, str):
        return ""
    s = html.unescape(text)
    s = re.sub(r"http\S+|www\.\S+", " ", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_and_tokenize(text: str) -> Tuple[str, List[str]]:
    """Produce lowercased, symbol-cleaned text and negation-safe tokens (for TF-IDF / audit)."""
    cleaned = clean_text_for_vader(text).lower()
    cleaned = re.sub(r"[^a-z0-9$%\s'-]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    raw_tokens = cleaned.split()
    tokens = [tok.strip("'-") for tok in raw_tokens if tok.strip("'-") and tok.strip("'-") not in NEGATION_SAFE_STOPWORDS]
    return cleaned, tokens


def preprocess_text_data(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean, deduplicate, parse UTC timestamps, and tokenize financial text records."""
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(), {
            "input_records": 0,
            "empty_removed": 0,
            "duplicates_removed": 0,
            "invalid_timestamps_removed": 0,
            "output_records": 0,
            "negation_preserved": True,
        }

    df = raw_df.copy()
    input_records = len(df)

    # Clean text for VADER and normalized/tokenized representation
    df["cleaned_text"] = df["raw_text"].fillna("").astype(str).apply(clean_text_for_vader)
    empty_mask = df["cleaned_text"].str.len() == 0
    empty_removed = int(empty_mask.sum())
    df = df[~empty_mask].copy()

    # Deduplicate by lowercased cleaned headline/text
    df["_dedup_key"] = df["cleaned_text"].str.lower()
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["_dedup_key"], keep="first").drop(columns=["_dedup_key"])
    duplicates_removed = before_dedup - len(df)

    # Parse publication timestamps to UTC
    def _parse_ts(val: Any) -> pd.Timestamp:
        if pd.isna(val):
            return pd.NaT
        if isinstance(val, (int, float, np.integer, np.floating)):
            try:
                return pd.to_datetime(float(val), unit="s", utc=True)
            except Exception:
                return pd.NaT
        try:
            ts = pd.to_datetime(val, utc=True, errors="coerce")
            return ts
        except Exception:
            return pd.NaT

    df["published_utc"] = df["published_raw"].apply(_parse_ts)
    invalid_ts = int(df["published_utc"].isna().sum())
    df = df.dropna(subset=["published_utc"]).copy()

    # Tokenization & negation-safe stop-word filtering
    norm_results = df["cleaned_text"].apply(normalize_and_tokenize)
    df["normalized_text"] = norm_results.apply(lambda x: x[0])
    df["tokens"] = norm_results.apply(lambda x: x[1])
    df["token_str"] = df["tokens"].apply(lambda toks: " ".join(toks))

    df = df.sort_values("published_utc", ascending=True).reset_index(drop=True)

    report: Dict[str, Any] = {
        "input_records": int(input_records),
        "empty_removed": empty_removed,
        "duplicates_removed": int(duplicates_removed),
        "invalid_timestamps_removed": invalid_ts,
        "output_records": int(len(df)),
        "negation_preserved": True,
    }
    return df, report
