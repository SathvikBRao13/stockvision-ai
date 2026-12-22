"""Stage 4: Feature Engineering & Hybrid Integration Layer.

Implements Report Sections 1.2.2, 3.2.5, 4.1.4, 4.2D, and 5.6 (pp. 71-72).
All technical indicators are strictly backward-looking to prevent look-ahead bias.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


def compute_technical_indicators(market_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly backward-looking technical indicators on chronological OHLCV data."""
    df = market_df.sort_values("Date").copy().reset_index(drop=True)
    close = df["Close"]

    # Simple Moving Averages (SMA)
    df["SMA_10"] = close.rolling(window=10, min_periods=10).mean()
    df["SMA_20"] = close.rolling(window=20, min_periods=20).mean()

    # Exponential Moving Averages (EMA)
    df["EMA_12"] = close.ewm(span=12, adjust=False, min_periods=12).mean()
    df["EMA_26"] = close.ewm(span=26, adjust=False, min_periods=26).mean()

    # MACD & Signal (Report §1.2.2 p. 13)
    df["MACD"] = df["EMA_12"] - df["EMA_26"]
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False, min_periods=9).mean()

    # RSI-14 (Report §1.2.2 p. 13)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    df["RSI_14"] = 100.0 - (100.0 / (1.0 + rs))
    # Handle zero-loss flat-up windows safely
    df.loc[avg_loss == 0.0, "RSI_14"] = 100.0

    # Price Change, Daily Return, and Rolling Volatility (Report §5.6.1 p. 71)
    df["Price_Change"] = close.diff()
    df["Daily_Return"] = close.pct_change()
    df["Volatility_10"] = df["Daily_Return"].rolling(window=10, min_periods=10).std() * np.sqrt(252)

    return df


def build_hybrid_dataset(
    market_df: pd.DataFrame,
    daily_sentiment_df: pd.DataFrame,
    use_technical_indicators: bool = True,
) -> Tuple[pd.DataFrame, List[str], List[str], Dict[str, Any]]:
    """Integrate OHLCV + technical indicators + temporally aligned sentiment features."""
    tech_df = compute_technical_indicators(market_df)

    if daily_sentiment_df is not None and not daily_sentiment_df.empty:
        merged = pd.merge(tech_df, daily_sentiment_df, on="Date", how="left")
    else:
        merged = tech_df.copy()
        merged["Sentiment_Score"] = np.nan
        merged["Discrete_Sentiment_Mean"] = np.nan
        merged["Positive_Count"] = np.nan
        merged["Neutral_Count"] = np.nan
        merged["Negative_Count"] = np.nan
        merged["News_Count"] = np.nan
        merged["Sentiment_Available"] = np.nan

    # Explicit availability flag distinguishes "no news matched" from "neutral news"
    merged["Sentiment_Available"] = merged["Sentiment_Available"].fillna(0).astype(int)
    merged["Sentiment_Score"] = merged["Sentiment_Score"].fillna(0.0)
    merged["Discrete_Sentiment_Mean"] = merged["Discrete_Sentiment_Mean"].fillna(0.0)
    for col in ("Positive_Count", "Neutral_Count", "Negative_Count", "News_Count"):
        merged[col] = merged[col].fillna(0).astype(int)

    # Drop leading rows with NaN from rolling windows if technical indicators are enabled
    rows_before_dropna = len(merged)
    if use_technical_indicators:
        base_features = ["Open", "High", "Low", "Close", "Volume", "SMA_10", "SMA_20", "Volatility_10", "RSI_14", "MACD"]
        model_df = merged.dropna(subset=base_features).copy().reset_index(drop=True)
    else:
        base_features = ["Close"]
        model_df = merged.dropna(subset=base_features).copy().reset_index(drop=True)

    sentiment_features = ["Sentiment_Score", "Positive_Count", "Negative_Count"]
    hybrid_features = base_features + sentiment_features

    warmup_rows_dropped = int(rows_before_dropna - len(model_df))
    matched_days = int((model_df["Sentiment_Available"] == 1).sum())
    coverage_pct = round(matched_days / len(model_df) * 100, 1) if len(model_df) > 0 else 0.0

    summary: Dict[str, Any] = {
        "rows_before_warmup_drop": int(rows_before_dropna),
        "warmup_rows_dropped": warmup_rows_dropped,
        "final_model_rows": int(len(model_df)),
        "price_features": base_features,
        "sentiment_features": sentiment_features,
        "hybrid_features": hybrid_features,
        "matched_news_days": matched_days,
        "news_coverage_pct": coverage_pct,
    }
    return model_df, base_features, hybrid_features, summary
