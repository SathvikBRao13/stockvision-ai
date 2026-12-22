"""Stage 3: Sentiment Analysis & Temporal Alignment Layer.

Implements Report Sections 1.3.3, 1.4, 2.5, 4.1.3, 4.2C, 5.5, and 5.6.2.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


# Compact financial headline seed corpus for the optional Naive Bayes comparator
# (clearly labelled as an educational baseline when selected).
_NB_SEED_TEXTS: List[Tuple[str, str]] = [
    ("company reported strong quarterly revenue growth and record profit", "Positive"),
    ("earnings beat analyst expectations raised full year guidance", "Positive"),
    ("analysts upgrade stock citing strong demand and expanding margins", "Positive"),
    ("shares surge after new product launch and partnership deal", "Positive"),
    ("record free cash flow dividend hike boost investor confidence", "Positive"),
    ("strong institutional buying lifts stock to new high", "Positive"),
    ("profit margins expanded significantly with robust sales outlook", "Positive"),
    ("company outperforms market peers on accelerating cloud growth", "Positive"),
    ("successful acquisition expected to boost annual earnings", "Positive"),
    ("revenue jumps beating consensus estimates across all segments", "Positive"),
    ("company reported decline in annual revenue and shrinking profit", "Negative"),
    ("earnings miss expectations cuts full year guidance", "Negative"),
    ("analysts downgrade stock citing valuation risk and weak demand", "Negative"),
    ("shares fall sharply after regulatory investigation announcement", "Negative"),
    ("supply chain disruptions weigh on operating margin outlook", "Negative"),
    ("company announces layoffs amid slowing sales and rising costs", "Negative"),
    ("broader selloff drags stock lower on heavy volume", "Negative"),
    ("losses widen quarterly disappointing investors and analysts", "Negative"),
    ("lawsuit and compliance concerns pressure share price", "Negative"),
    ("weak consumer spending outlook hurts forecast", "Negative"),
    ("company announced date for upcoming quarterly financial results", "Neutral"),
    ("shares trading sideways ahead of central bank policy meeting", "Neutral"),
    ("board schedules annual general shareholder meeting next month", "Neutral"),
    ("company files routine quarterly regulatory report", "Neutral"),
    ("market briefing mentions stock alongside sector peers", "Neutral"),
    ("executive scheduled to speak at upcoming investor conference", "Neutral"),
    ("stock hovers near moving average on average trading volume", "Neutral"),
    ("quarterly filing confirms previously announced share count", "Neutral"),
    ("industry conference features product overview presentation", "Neutral"),
    ("trading session closes little changed awaiting economic data", "Neutral"),
]


def _build_naive_bayes_model(custom_labeled_df: pd.DataFrame | None = None) -> Tuple[Pipeline, str]:
    """Train a lightweight TF-IDF + Multinomial Naive Bayes classifier."""
    if (
        custom_labeled_df is not None
        and "label" in custom_labeled_df.columns
        and custom_labeled_df["label"].notna().sum() >= 10
    ):
        valid = custom_labeled_df.dropna(subset=["token_str", "label"]).copy()
        valid["label_norm"] = valid["label"].astype(str).str.strip().str.title()
        valid = valid[valid["label_norm"].isin(["Positive", "Neutral", "Negative"])]
        if valid["label_norm"].nunique() >= 2 and len(valid) >= 10:
            texts = valid["token_str"].tolist()
            labels = valid["label_norm"].tolist()
            model = Pipeline(
                [
                    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
                    ("nb", MultinomialNB(alpha=0.5)),
                ]
            )
            model.fit(texts, labels)
            return model, f"Uploaded CSV labels ({len(valid)} rows)"

    texts = [t for t, _ in _NB_SEED_TEXTS]
    labels = [l for _, l in _NB_SEED_TEXTS]
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
            ("nb", MultinomialNB(alpha=0.5)),
        ]
    )
    model.fit(texts, labels)
    return model, f"Built-in financial seed corpus ({len(texts)} samples, demo baseline)"


def _get_timezone(tz_name: str) -> ZoneInfo:
    try:
        return ZoneInfo(tz_name)
    except Exception:
        return ZoneInfo("UTC")


def align_timestamp_to_trading_day(
    published_utc: pd.Timestamp,
    trading_dates_sorted: List[date],
    market_tz: str = "America/New_York",
    close_hour: int = 16,
    close_minute: int = 0,
) -> Tuple[date | None, str]:
    """Strictly align a publication timestamp to avoid look-ahead bias (Report §1.4.1, §3.8.3).

    - News published ON a trading day BEFORE market close aligns to THAT trading day.
    - News published ON a trading day AT/AFTER market close shifts to the NEXT trading day
      so it can never leak into predicting the already-closed session.
    - News published on weekends/holidays rolls forward to the next available trading day.
    """
    if pd.isna(published_utc) or not trading_dates_sorted:
        return None, "Dropped (missing timestamp)"

    tz = _get_timezone(market_tz)
    local_ts = published_utc.tz_convert(tz)
    local_date = local_ts.date()
    trading_set = set(trading_dates_sorted)

    is_after_close = (local_ts.hour, local_ts.minute) >= (close_hour, close_minute)

    if local_date in trading_set:
        if not is_after_close:
            return local_date, "Same-day (pre-close)"
        # Shift strictly to next available trading day
        for td in trading_dates_sorted:
            if td > local_date:
                return td, "Shifted next trading day (post-close)"
        # After the last historical date in the dataset — keep target as next session placeholder
        return None, "Post-dataset (after latest close; available for live forecast)"

    # Non-trading day (weekend / holiday): roll forward to next trading day
    for td in trading_dates_sorted:
        if td > local_date:
            return td, "Rolled forward (weekend/holiday)"

    if local_date > trading_dates_sorted[-1]:
        return None, "Post-dataset (future/weekend)"
    return None, "Outside selected period"


def score_and_align_sentiment(
    clean_text_df: pd.DataFrame,
    trading_dates: pd.Series,
    method: str = "VADER (Lexicon-Based)",
    threshold: float = 0.05,
    market_tz: str = "America/New_York",
    close_hour: int = 16,
    close_minute: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Score financial text records, apply strict temporal alignment, and aggregate daily."""
    trading_dates_sorted = sorted(pd.to_datetime(trading_dates).dt.date.unique().tolist())

    empty_summary: Dict[str, Any] = {
        "method": method,
        "threshold": threshold,
        "model_note": "",
        "total_scored": 0,
        "aligned_same_day": 0,
        "shifted_next_day": 0,
        "rolled_weekend_holiday": 0,
        "outside_range_or_post_latest": 0,
        "avg_sentiment": 0.0,
    }
    if clean_text_df is None or clean_text_df.empty:
        return pd.DataFrame(), pd.DataFrame(), empty_summary

    df = clean_text_df.copy()

    # 1. Score sentiment
    if method.startswith("Naive Bayes"):
        nb_model, nb_note = _build_naive_bayes_model(df)
        classes = list(nb_model.classes_)
        probs = nb_model.predict_proba(df["token_str"].fillna("").tolist())
        pos_idx = classes.index("Positive") if "Positive" in classes else None
        neg_idx = classes.index("Negative") if "Negative" in classes else None
        scores = []
        sentiments = []
        for p in probs:
            p_pos = float(p[pos_idx]) if pos_idx is not None else 0.0
            p_neg = float(p[neg_idx]) if neg_idx is not None else 0.0
            compound = p_pos - p_neg
            scores.append(compound)
            if compound >= threshold:
                sentiments.append("Positive")
            elif compound <= -threshold:
                sentiments.append("Negative")
            else:
                sentiments.append("Neutral")
        df["Sentiment_Score"] = scores
        df["Sentiment"] = sentiments
        model_note = f"TF-IDF + MultinomialNB trained on {nb_note}"
    else:
        analyzer = SentimentIntensityAnalyzer()
        scores = []
        sentiments = []
        for text in df["cleaned_text"].tolist():
            compound = float(analyzer.polarity_scores(text)["compound"])
            scores.append(compound)
            if compound >= threshold:
                sentiments.append("Positive")
            elif compound <= -threshold:
                sentiments.append("Negative")
            else:
                sentiments.append("Neutral")
        df["Sentiment_Score"] = scores
        df["Sentiment"] = sentiments
        model_note = "VADER lexicon + rule-based compound score in [-1, +1]"

    # Discrete polarity encoding per Report Section 5.5.3 (p. 70)
    polarity_map = {"Positive": 1, "Neutral": 0, "Negative": -1}
    df["Discrete_Polarity"] = df["Sentiment"].map(polarity_map).astype(int)

    # 2. Strict timestamp alignment
    tz = _get_timezone(market_tz)
    df["Published_Local"] = df["published_utc"].dt.tz_convert(tz).dt.strftime("%Y-%m-%d %H:%M %Z")

    aligned_dates: List[date | None] = []
    alignment_notes: List[str] = []
    for ts in df["published_utc"]:
        ad, note = align_timestamp_to_trading_day(
            ts,
            trading_dates_sorted,
            market_tz=market_tz,
            close_hour=close_hour,
            close_minute=close_minute,
        )
        aligned_dates.append(ad)
        alignment_notes.append(note)

    df["Aligned_Date"] = aligned_dates
    df["Alignment_Status"] = alignment_notes
    df["Display_Date"] = df["published_utc"].dt.tz_convert(tz).dt.date

    # 3. Daily aggregation (only records aligned to a valid historical trading day)
    aligned_valid = df[df["Aligned_Date"].notna()].copy()
    if not aligned_valid.empty:
        daily = (
            aligned_valid.groupby("Aligned_Date")
            .agg(
                Sentiment_Score=("Sentiment_Score", "mean"),
                Discrete_Sentiment_Mean=("Discrete_Polarity", "mean"),
                Positive_Count=("Sentiment", lambda s: int((s == "Positive").sum())),
                Neutral_Count=("Sentiment", lambda s: int((s == "Neutral").sum())),
                Negative_Count=("Sentiment", lambda s: int((s == "Negative").sum())),
                News_Count=("Sentiment", "count"),
            )
            .reset_index()
            .rename(columns={"Aligned_Date": "Date"})
        )
        daily["Sentiment_Available"] = 1
    else:
        daily = pd.DataFrame(
            columns=[
                "Date",
                "Sentiment_Score",
                "Discrete_Sentiment_Mean",
                "Positive_Count",
                "Neutral_Count",
                "Negative_Count",
                "News_Count",
                "Sentiment_Available",
            ]
        )

    alignment_counts = df["Alignment_Status"].value_counts().to_dict()
    same_day = int(alignment_counts.get("Same-day (pre-close)", 0))
    shifted_next = int(alignment_counts.get("Shifted next trading day (post-close)", 0))
    rolled_wknd = int(alignment_counts.get("Rolled forward (weekend/holiday)", 0))
    outside_or_post = int(len(df) - same_day - shifted_next - rolled_wknd)

    summary = {
        "method": method,
        "threshold": float(threshold),
        "model_note": model_note,
        "market_tz": market_tz,
        "cutoff_time": f"{close_hour:02d}:{close_minute:02d} {market_tz}",
        "total_scored": int(len(df)),
        "aligned_same_day": same_day,
        "shifted_next_day": shifted_next,
        "rolled_weekend_holiday": rolled_wknd,
        "outside_range_or_post_latest": outside_or_post,
        "matched_trading_days": int(len(daily)),
        "avg_sentiment": float(df["Sentiment_Score"].mean()),
        "positive_pct": round(float((df["Sentiment"] == "Positive").mean() * 100), 1),
        "neutral_pct": round(float((df["Sentiment"] == "Neutral").mean() * 100), 1),
        "negative_pct": round(float((df["Sentiment"] == "Negative").mean() * 100), 1),
    }

    return df, daily, summary
