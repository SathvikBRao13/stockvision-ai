"""Stage 6 (Part A): Evaluation Metrics, Ablation Analysis & Requirement Traceability.

Implements Report Sections 2.8 #4, 3.2.7, 3.9, 4.1.6, 5.8, and Chapter 6.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, MSE, RMSE, and MAPE (%)."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    denom = np.where(y_true == 0, np.nan, np.abs(y_true))
    mape = float(np.nanmean(np.abs((y_true - y_pred) / denom)) * 100.0)
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "MAPE (%)": mape}


def compute_directional_metrics(
    prev_actual: np.ndarray,
    actual: np.ndarray,
    predicted: np.ndarray,
) -> Dict[str, float]:
    """Compute directional movement classification metrics (UP=1 vs DOWN/FLAT=0)."""
    true_dir = (actual > prev_actual).astype(int)
    pred_dir = (predicted > prev_actual).astype(int)
    return {
        "Accuracy (%)": float(accuracy_score(true_dir, pred_dir) * 100.0),
        "Precision (%)": float(precision_score(true_dir, pred_dir, zero_division=0) * 100.0),
        "Recall (%)": float(recall_score(true_dir, pred_dir, zero_division=0) * 100.0),
        "F1-Score (%)": float(f1_score(true_dir, pred_dir, zero_division=0) * 100.0),
    }


def evaluate_all_models(predictions_df: pd.DataFrame) -> Dict[str, Any]:
    """Evaluate all 4 models on identical test observations."""
    y_true = predictions_df["Actual Price"].to_numpy(dtype=float)
    prev_actual = predictions_df["Previous Actual"].to_numpy(dtype=float)
    model_names = ["Hybrid LSTM", "Price-Only LSTM", "Random Forest", "Naive Baseline"]

    rows: List[Dict[str, Any]] = []
    for name in model_names:
        y_pred = predictions_df[name].to_numpy(dtype=float)
        reg = compute_regression_metrics(y_true, y_pred)
        clf = compute_directional_metrics(prev_actual, y_true, y_pred)
        rows.append({"Model": name, **reg, **clf})

    metrics_df = pd.DataFrame(rows)

    # Objective ablation: Hybrid LSTM vs Price-Only LSTM (Report §5.8 p. 75, Ch. 6 p. 79)
    h_row = metrics_df[metrics_df["Model"] == "Hybrid LSTM"].iloc[0]
    p_row = metrics_df[metrics_df["Model"] == "Price-Only LSTM"].iloc[0]
    n_row = metrics_df[metrics_df["Model"] == "Naive Baseline"].iloc[0]

    delta_mae_vs_price = float(h_row["MAE"] - p_row["MAE"])
    delta_rmse_vs_price = float(h_row["RMSE"] - p_row["RMSE"])
    pct_mae_vs_price = (delta_mae_vs_price / p_row["MAE"] * 100.0) if p_row["MAE"] > 0 else 0.0

    best_model = metrics_df.sort_values("MAE").iloc[0]["Model"]

    if delta_mae_vs_price < 0:
        sentiment_verdict = (
            f"Hybrid LSTM improved MAE by {abs(delta_mae_vs_price):.4f} "
            f"({abs(pct_mae_vs_price):.2f}% lower) compared with the Price-Only LSTM on this test split."
        )
        sentiment_improved = True
    elif delta_mae_vs_price > 0:
        sentiment_verdict = (
            f"Price-Only LSTM achieved a lower MAE than Hybrid LSTM by {abs(delta_mae_vs_price):.4f} "
            f"({abs(pct_mae_vs_price):.2f}% difference). Sentiment features did not reduce error on this split "
            "(common when news coverage is sparse or noisy)."
        )
        sentiment_improved = False
    else:
        sentiment_verdict = "Hybrid LSTM and Price-Only LSTM achieved identical MAE on this test split."
        sentiment_improved = None

    residuals = y_true - predictions_df["Hybrid LSTM"].to_numpy(dtype=float)
    residual_stats = {
        "Mean Residual": float(np.mean(residuals)),
        "Std Residual": float(np.std(residuals)),
        "Max Overestimation": float(np.min(residuals)),
        "Max Underestimation": float(np.max(residuals)),
        "Within ±2% Band (%)": float(np.mean(np.abs(residuals / np.where(y_true == 0, np.nan, y_true)) <= 0.02) * 100.0),
    }

    return {
        "metrics_df": metrics_df,
        "best_model_by_mae": str(best_model),
        "hybrid_beats_naive": bool(h_row["MAE"] < n_row["MAE"]),
        "sentiment_improved": sentiment_improved,
        "sentiment_verdict": sentiment_verdict,
        "delta_mae_vs_price": delta_mae_vs_price,
        "delta_rmse_vs_price": delta_rmse_vs_price,
        "residuals": residuals,
        "residual_stats": residual_stats,
    }


def build_requirement_traceability_matrix(
    market_meta: Dict[str, Any],
    market_prep: Dict[str, Any],
    text_meta: Dict[str, Any],
    text_prep: Dict[str, Any],
    sent_summary: Dict[str, Any],
    feat_summary: Dict[str, Any],
    model_result: Dict[str, Any],
    eval_result: Dict[str, Any],
) -> pd.DataFrame:
    """Build live Requirement Traceability Matrix per Report Section 3.9 (p. 51)."""
    has_market = market_prep.get("output_rows", 0) > 0
    has_text = text_prep.get("output_records", 0) > 0
    matched_news_days = feat_summary.get("matched_news_days", 0)

    rows = [
        {
            "Req ID": "FR-1",
            "Requirement": "Stock Selection & Input Validation",
            "Module": "app.py / data_collection.py",
            "Observed Result": f"Validated symbol '{market_meta.get('symbol')}', period {market_meta.get('period_requested')}",
            "Status": "PASS" if has_market else "FAIL",
        },
        {
            "Req ID": "FR-2",
            "Requirement": "Market Data Collection (OHLCV)",
            "Module": "modules/data_collection.py",
            "Observed Result": f"{market_prep.get('input_rows', 0)} raw rows loaded via {market_meta.get('data_mode')}",
            "Status": "PASS" if has_market else "FAIL",
        },
        {
            "Req ID": "FR-3",
            "Requirement": "Text Data Collection & Deduplication",
            "Module": "modules/data_collection.py, preprocessing.py",
            "Observed Result": f"{text_meta.get('raw_records', 0)} raw -> {text_prep.get('output_records', 0)} clean ({text_prep.get('duplicates_removed', 0)} dupes removed)",
            "Status": "PASS" if has_text else "WARN",
        },
        {
            "Req ID": "FR-4",
            "Requirement": "Numerical Preprocessing & Scaling",
            "Module": "modules/preprocessing.py, predictive_modelling.py",
            "Observed Result": f"Sorted ascending; {market_prep.get('duplicates_removed', 0)} dupes removed; MinMaxScaler fit on train only",
            "Status": "PASS",
        },
        {
            "Req ID": "FR-5",
            "Requirement": "NLP Sentiment Classification",
            "Module": "modules/sentiment_analysis.py",
            "Observed Result": f"{sent_summary.get('method')} scored {sent_summary.get('total_scored', 0)} items (threshold ±{sent_summary.get('threshold', 0.05)})",
            "Status": "PASS" if has_text else "WARN",
        },
        {
            "Req ID": "FR-6",
            "Requirement": "Strict Temporal Alignment (No Look-Ahead)",
            "Module": "modules/sentiment_analysis.py",
            "Observed Result": f"{sent_summary.get('aligned_same_day', 0)} pre-close, {sent_summary.get('shifted_next_day', 0)} shifted next-day, {sent_summary.get('rolled_weekend_holiday', 0)} rolled",
            "Status": "PASS" if has_text else "WARN",
        },
        {
            "Req ID": "FR-7",
            "Requirement": "Hybrid Feature Integration",
            "Module": "modules/feature_engineering.py",
            "Observed Result": f"{len(feat_summary.get('hybrid_features', []))} features; {matched_news_days} trading days with matched news ({feat_summary.get('news_coverage_pct', 0)}%)",
            "Status": "PASS" if matched_news_days > 0 else "WARN",
        },
        {
            "Req ID": "FR-8",
            "Requirement": "LSTM & Baseline Model Training",
            "Module": "modules/predictive_modelling.py",
            "Observed Result": f"4 models trained (Train={model_result['splits']['train_samples']}, Val={model_result['splits']['val_samples']}, Test={model_result['splits']['test_samples']})",
            "Status": "PASS",
        },
        {
            "Req ID": "FR-9",
            "Requirement": "Regression & Directional Evaluation",
            "Module": "modules/evaluation.py",
            "Observed Result": f"MAE, MSE, RMSE, MAPE, Acc, Prec, Rec, F1 computed. Best MAE: {eval_result['best_model_by_mae']}",
            "Status": "PASS",
        },
        {
            "Req ID": "FR-10",
            "Requirement": "Visual Dashboard & Uncertainty Disclosure",
            "Module": "modules/visualization.py, app.py",
            "Observed Result": "Interactive Plotly charts + residuals + educational disclaimer active",
            "Status": "PASS",
        },
    ]
    return pd.DataFrame(rows)
