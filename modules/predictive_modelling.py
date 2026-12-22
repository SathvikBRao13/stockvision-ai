"""Stage 5: Predictive Modelling Layer.

Implements Report Sections 1.4, 2.2-2.4, 3.8.3, 4.1.5, 4.2E, and 5.7-5.8.
Trains and compares four models on the exact same chronological split:
  1. Hybrid LSTM (Market/Technical + Sentiment features) — proposed model
  2. Price-Only Baseline LSTM (no sentiment features) — ablation baseline
  3. Random Forest Regressor (tabular ML comparator on same windows)
  4. Naive Baseline (next close = previous close)
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam


def _set_seeds(seed: int = 42) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _create_chronological_sequences(
    model_df: pd.DataFrame,
    feature_cols: List[str],
    sequence_length: int,
    train_ratio: float,
    val_ratio: float,
) -> Dict[str, Any]:
    """Scale using training split only and construct Train/Val/Test sequences."""
    n = len(model_df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    features = model_df[feature_cols].to_numpy(dtype=float)
    target = model_df[["Close"]].to_numpy(dtype=float)
    dates = model_df["Date"].tolist()

    # Fit scalers STRICTLY on training observations only (zero data leakage)
    feature_scaler = MinMaxScaler()
    target_scaler = MinMaxScaler()
    feature_scaler.fit(features[:train_end])
    target_scaler.fit(target[:train_end])

    scaled_features = feature_scaler.transform(features)
    scaled_target = target_scaler.transform(target)

    X_train, y_train = [], []
    X_val, y_val = [], []
    X_test, y_test = [], []
    test_dates: List[Any] = []
    prev_actual_test: List[float] = []
    actual_test_raw: List[float] = []

    for i in range(sequence_length, n):
        seq = scaled_features[i - sequence_length : i]
        if i < train_end:
            X_train.append(seq)
            y_train.append(scaled_target[i])
        elif i < val_end:
            X_val.append(seq)
            y_val.append(scaled_target[i])
        else:
            X_test.append(seq)
            y_test.append(scaled_target[i])
            test_dates.append(dates[i])
            prev_actual_test.append(float(target[i - 1, 0]))
            actual_test_raw.append(float(target[i, 0]))

    return {
        "feature_cols": feature_cols,
        "feature_scaler": feature_scaler,
        "target_scaler": target_scaler,
        "scaled_features": scaled_features,
        "X_train": np.array(X_train, dtype=np.float32),
        "y_train": np.array(y_train, dtype=np.float32),
        "X_val": np.array(X_val, dtype=np.float32),
        "y_val": np.array(y_val, dtype=np.float32),
        "X_test": np.array(X_test, dtype=np.float32),
        "y_test": np.array(y_test, dtype=np.float32),
        "test_dates": test_dates,
        "prev_actual_test": np.array(prev_actual_test, dtype=float),
        "actual_test": np.array(actual_test_raw, dtype=float),
        "train_end_idx": train_end,
        "val_end_idx": val_end,
        "train_date_range": f"{dates[0]} to {dates[max(0, train_end - 1)]}",
        "val_date_range": f"{dates[train_end]} to {dates[max(train_end, val_end - 1)]}" if val_end > train_end else "N/A",
        "test_date_range": f"{dates[val_end]} to {dates[-1]}" if n > val_end else "N/A",
    }


def _build_lstm_model(
    sequence_length: int,
    n_features: int,
    lstm_units: int,
    dropout: float,
    learning_rate: float,
) -> Sequential:
    """Build the 2-layer stacked LSTM architecture described in the report."""
    model = Sequential(
        [
            Input(shape=(sequence_length, n_features)),
            LSTM(lstm_units, return_sequences=True),
            Dropout(dropout),
            LSTM(lstm_units),
            Dropout(dropout),
            Dense(max(16, lstm_units // 2), activation="relu"),
            Dense(1),
        ]
    )
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="mean_squared_error",
    )
    return model


def _train_single_lstm(
    seq_data: Dict[str, Any],
    lstm_units: int,
    dropout: float,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    use_early_stopping: bool,
    seed: int = 42,
) -> Tuple[Sequential, Dict[str, List[float]], np.ndarray, float, int]:
    """Train one LSTM model, predict on test set and next day, return artifacts."""
    _set_seeds(seed)
    X_train, y_train = seq_data["X_train"], seq_data["y_train"]
    X_val, y_val = seq_data["X_val"], seq_data["y_val"]
    X_test = seq_data["X_test"]
    target_scaler: MinMaxScaler = seq_data["target_scaler"]

    model = _build_lstm_model(
        sequence_length=X_train.shape[1],
        n_features=X_train.shape[2],
        lstm_units=lstm_units,
        dropout=dropout,
        learning_rate=learning_rate,
    )

    callbacks = []
    if use_early_stopping and len(X_val) > 0:
        callbacks.append(
            EarlyStopping(
                monitor="val_loss",
                patience=8,
                restore_best_weights=True,
            )
        )

    fit_kwargs: Dict[str, Any] = {
        "epochs": epochs,
        "batch_size": batch_size,
        "shuffle": False,
        "verbose": 0,
        "callbacks": callbacks,
    }
    if len(X_val) > 0:
        fit_kwargs["validation_data"] = (X_val, y_val)

    history = model.fit(X_train, y_train, **fit_kwargs)
    hist_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    epochs_ran = len(hist_dict.get("loss", []))

    # Inverse-transform test predictions to original currency scale
    preds_scaled = model.predict(X_test, verbose=0)
    preds = target_scaler.inverse_transform(preds_scaled).flatten()

    # Next-day forecast using the most recent sequence_length observations
    latest_seq = seq_data["scaled_features"][-X_train.shape[1] :].reshape(1, X_train.shape[1], X_train.shape[2])
    next_scaled = model.predict(latest_seq, verbose=0)
    next_price = float(target_scaler.inverse_transform(next_scaled)[0, 0])

    return model, hist_dict, preds, next_price, epochs_ran


def run_comparative_modelling(
    model_df: pd.DataFrame,
    price_features: List[str],
    hybrid_features: List[str],
    sequence_length: int = 30,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    lstm_units: int = 50,
    dropout: float = 0.2,
    epochs: int = 30,
    batch_size: int = 16,
    learning_rate: float = 0.001,
    use_early_stopping: bool = True,
    signal_threshold_pct: float = 0.5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train Hybrid LSTM, Price-Only LSTM, Random Forest, and Naive Baseline chronologically."""
    hybrid_seq = _create_chronological_sequences(
        model_df, hybrid_features, sequence_length, train_ratio, val_ratio
    )
    price_seq = _create_chronological_sequences(
        model_df, price_features, sequence_length, train_ratio, val_ratio
    )

    if len(hybrid_seq["X_train"]) < 10 or len(hybrid_seq["X_test"]) < 3:
        raise ValueError(
            "Insufficient observations after applying rolling indicators and sequence window. "
            "Please select a longer date range (recommended: at least 1 year) or smaller sequence length."
        )

    # 1. Hybrid LSTM (proposed model: Market/Technical + Sentiment)
    hybrid_model, hybrid_hist, hybrid_preds, hybrid_next, hybrid_epochs_ran = _train_single_lstm(
        hybrid_seq,
        lstm_units=lstm_units,
        dropout=dropout,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        use_early_stopping=use_early_stopping,
        seed=seed,
    )

    # 2. Price-Only Baseline LSTM (ablation: same config, NO sentiment features)
    _, price_hist, price_preds, price_next, price_epochs_ran = _train_single_lstm(
        price_seq,
        lstm_units=lstm_units,
        dropout=dropout,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        use_early_stopping=use_early_stopping,
        seed=seed,
    )

    # 3. Random Forest Regressor (Report §4.1.5, §4.2E comparator on exact same windows)
    X_tr_rf = hybrid_seq["X_train"].reshape(hybrid_seq["X_train"].shape[0], -1)
    y_tr_rf = hybrid_seq["y_train"].flatten()
    X_te_rf = hybrid_seq["X_test"].reshape(hybrid_seq["X_test"].shape[0], -1)

    rf_model = RandomForestRegressor(n_estimators=150, max_depth=8, random_state=seed, n_jobs=-1)
    rf_model.fit(X_tr_rf, y_tr_rf)
    rf_preds_scaled = rf_model.predict(X_te_rf).reshape(-1, 1)
    rf_preds = hybrid_seq["target_scaler"].inverse_transform(rf_preds_scaled).flatten()

    latest_rf = hybrid_seq["scaled_features"][-sequence_length:].reshape(1, -1)
    rf_next = float(hybrid_seq["target_scaler"].inverse_transform(rf_model.predict(latest_rf).reshape(-1, 1))[0, 0])

    # 4. Naive Baseline (tomorrow's close = previous trading day's close)
    naive_preds = hybrid_seq["prev_actual_test"].copy()
    last_close = float(model_df["Close"].iloc[-1])
    naive_next = last_close

    # Model-estimate directional signal (educational only — Report p. 80)
    expected_change_pct = ((hybrid_next - last_close) / last_close) * 100.0 if last_close else 0.0
    if expected_change_pct >= signal_threshold_pct:
        signal = "BUY"
    elif expected_change_pct <= -signal_threshold_pct:
        signal = "SELL"
    else:
        signal = "HOLD"

    predictions_df = pd.DataFrame(
        {
            "Date": hybrid_seq["test_dates"],
            "Previous Actual": hybrid_seq["prev_actual_test"],
            "Actual Price": hybrid_seq["actual_test"],
            "Hybrid LSTM": hybrid_preds,
            "Price-Only LSTM": price_preds,
            "Random Forest": rf_preds,
            "Naive Baseline": naive_preds,
        }
    )

    return {
        "predictions_df": predictions_df,
        "history": {
            "hybrid": hybrid_hist,
            "price_only": price_hist,
        },
        "epochs_ran": {
            "hybrid": hybrid_epochs_ran,
            "price_only": price_epochs_ran,
        },
        "next_day": {
            "last_close": last_close,
            "Hybrid LSTM": hybrid_next,
            "Price-Only LSTM": price_next,
            "Random Forest": rf_next,
            "Naive Baseline": naive_next,
            "expected_change_pct": expected_change_pct,
            "signal": signal,
            "signal_threshold_pct": signal_threshold_pct,
        },
        "splits": {
            "train_samples": int(len(hybrid_seq["X_train"])),
            "val_samples": int(len(hybrid_seq["X_val"])),
            "test_samples": int(len(hybrid_seq["X_test"])),
            "train_date_range": hybrid_seq["train_date_range"],
            "val_date_range": hybrid_seq["val_date_range"],
            "test_date_range": hybrid_seq["test_date_range"],
            "train_ratio": train_ratio,
            "val_ratio": val_ratio,
            "test_ratio": round(max(0.0, 1.0 - train_ratio - val_ratio), 4),
        },
        "config": {
            "architecture": f"LSTM({lstm_units}, return_seq=True) -> Dropout({dropout}) -> LSTM({lstm_units}) -> Dropout({dropout}) -> Dense({max(16, lstm_units // 2)}, relu) -> Dense(1)",
            "sequence_length": int(sequence_length),
            "lstm_units": int(lstm_units),
            "dropout": float(dropout),
            "epochs_max": int(epochs),
            "epochs_ran_hybrid": int(hybrid_epochs_ran),
            "epochs_ran_price_only": int(price_epochs_ran),
            "batch_size": int(batch_size),
            "learning_rate": float(learning_rate),
            "early_stopping": bool(use_early_stopping),
            "random_seed": int(seed),
            "prediction_target": "Next-day Closing Price (Regression)",
            "forecast_horizon": "1 Trading Day Ahead (t+1)",
            "hybrid_features": hybrid_features,
            "price_features": price_features,
            "scaler": "MinMaxScaler [0, 1] fit strictly on training split",
            "shuffle": False,
        },
        "hybrid_param_count": int(hybrid_model.count_params()),
    }
