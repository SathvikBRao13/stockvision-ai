"""Visualization module using Plotly with clean financial-terminal styling.

Design choices to guarantee zero overlapping text at any viewport width:
- Chart titles are rendered by Streamlit above each figure (not inside Plotly's
  crowded top margin).
- Legends sit horizontally below the x-axis with generous bottom margin.
- Right-side annotations sit outside the plot area via paper coordinates.
- Axes use automargin=True so tick labels and units never clip.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


PALETTE = {
    "canvas": "#050507",
    "surface": "#0c0d12",
    "grid": "rgba(161, 161, 170, 0.12)",
    "axis": "rgba(161, 161, 170, 0.28)",
    "text": "#f4f4f5",
    "muted": "#a1a1aa",
    "blue": "#38bdf8",
    "teal": "#2dd4bf",
    "amber": "#eab308",
    "slate": "#93c5fd",
    "green": "#22c55e",
    "red": "#ef4444",
    "gray": "#71717a",
}


def _base_layout(
    fig: go.Figure,
    height: int = 380,
    top: int = 18,
    bottom: int = 78,
    left: int = 58,
    right: int = 24,
    legend_y: float = -0.18,
    show_legend: bool = True,
) -> go.Figure:
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            color=PALETTE["text"],
            family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Roboto, sans-serif",
            size=12,
        ),
        height=height,
        margin=dict(l=left, r=right, t=top, b=bottom),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="#1f242c",
            bordercolor="#30363d",
            font=dict(color=PALETTE["text"], size=12),
        ),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=legend_y,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0,
            font=dict(color=PALETTE["muted"], size=11.5),
            itemwidth=30,
        ),
    )
    fig.update_xaxes(
        gridcolor=PALETTE["grid"],
        linecolor=PALETTE["axis"],
        tickfont=dict(color=PALETTE["muted"], size=11),
        title_font=dict(color=PALETTE["muted"], size=11),
        zeroline=False,
        automargin=True,
    )
    fig.update_yaxes(
        gridcolor=PALETTE["grid"],
        linecolor=PALETTE["axis"],
        tickfont=dict(color=PALETTE["muted"], size=11),
        title_font=dict(color=PALETTE["muted"], size=11),
        zeroline=False,
        automargin=True,
    )
    return fig


def apply_chart_theme(fig: go.Figure, is_light: bool = False) -> go.Figure:
    """Adjust Plotly chart text, grid, and hover colors for Light or Dark mode."""
    if not is_light:
        return fig
    text_c = "#18181b"
    muted_c = "#52525b"
    grid_c = "rgba(24, 24, 27, 0.10)"
    axis_c = "rgba(24, 24, 27, 0.24)"
    fig.update_layout(
        font=dict(color=text_c),
        hoverlabel=dict(bgcolor="#ffffff", bordercolor="#e4e4e7", font=dict(color=text_c, size=12)),
        legend=dict(font=dict(color=muted_c, size=11.5)),
    )
    fig.update_xaxes(gridcolor=grid_c, linecolor=axis_c, tickfont=dict(color=muted_c, size=11), title_font=dict(color=muted_c, size=11))
    fig.update_yaxes(gridcolor=grid_c, linecolor=axis_c, tickfont=dict(color=muted_c, size=11), title_font=dict(color=muted_c, size=11))
    for ann in fig.layout.annotations or []:
        if ann.font and ann.font.color == PALETTE["muted"]:
            ann.font.color = muted_c
    return fig


def plot_candlestick_technicals(df: pd.DataFrame, symbol: str, currency: str = "USD") -> go.Figure:
    """OHLC candlestick chart with moving averages and volume subplot."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.74, 0.26],
    )

    fig.add_trace(
        go.Candlestick(
            x=df["Date"],
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Price (OHLC)",
            increasing_line_color=PALETTE["green"],
            increasing_fillcolor=PALETTE["green"],
            decreasing_line_color=PALETTE["red"],
            decreasing_fillcolor=PALETTE["red"],
            line=dict(width=1),
        ),
        row=1,
        col=1,
    )

    if "SMA_10" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["Date"],
                y=df["SMA_10"],
                mode="lines",
                name="SMA 10",
                line=dict(color=PALETTE["blue"], width=1.4),
            ),
            row=1,
            col=1,
        )
    if "SMA_20" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["Date"],
                y=df["SMA_20"],
                mode="lines",
                name="SMA 20",
                line=dict(color=PALETTE["amber"], width=1.4),
            ),
            row=1,
            col=1,
        )
    if "EMA_12" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["Date"],
                y=df["EMA_12"],
                mode="lines",
                name="EMA 12",
                line=dict(color=PALETTE["teal"], width=1.2, dash="dot"),
            ),
            row=1,
            col=1,
        )

    vol_colors = [
        "rgba(63, 185, 80, 0.45)" if c >= o else "rgba(248, 81, 73, 0.45)"
        for c, o in zip(df["Close"], df["Open"])
    ]
    fig.add_trace(
        go.Bar(
            x=df["Date"],
            y=df["Volume"],
            name="Volume",
            marker_color=vol_colors,
            marker_line_width=0,
        ),
        row=2,
        col=1,
    )

    fig = _base_layout(fig, height=440, top=16, bottom=78, legend_y=-0.14)
    fig.update_layout(xaxis_rangeslider_visible=False)
    fig.update_yaxes(title_text=currency, row=1, col=1)
    fig.update_yaxes(title_text="Vol", row=2, col=1, nticks=3)
    return fig


def plot_rsi_macd(df: pd.DataFrame, symbol: str) -> go.Figure:
    """RSI-14 and MACD subplots with clean non-overlapping titles and legend."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.14,
        row_heights=[0.48, 0.52],
        subplot_titles=("RSI (14)", "MACD (12, 26, 9)"),
    )

    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["RSI_14"],
            name="RSI-14",
            line=dict(color=PALETTE["blue"], width=1.7),
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=70, line_dash="dash", line_width=1, line_color="rgba(248,81,73,0.55)", row=1, col=1)
    fig.add_hline(y=30, line_dash="dash", line_width=1, line_color="rgba(63,185,80,0.55)", row=1, col=1)

    macd_hist = df["MACD"] - df["MACD_Signal"]
    hist_colors = [
        "rgba(63, 185, 80, 0.50)" if v >= 0 else "rgba(248, 81, 73, 0.50)"
        for v in macd_hist.fillna(0)
    ]
    fig.add_trace(
        go.Bar(x=df["Date"], y=macd_hist, name="Histogram", marker_color=hist_colors, marker_line_width=0),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["MACD"],
            name="MACD",
            line=dict(color=PALETTE["teal"], width=1.6),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["MACD_Signal"],
            name="Signal",
            line=dict(color=PALETTE["amber"], width=1.4),
        ),
        row=2,
        col=1,
    )

    fig = _base_layout(fig, height=400, top=34, bottom=78, legend_y=-0.16)
    fig.update_annotations(font=dict(color=PALETTE["muted"], size=12), yshift=4)
    fig.update_yaxes(range=[0, 100], nticks=5, row=1, col=1)
    return fig


def plot_sentiment_trend(sentiment_df: pd.DataFrame, symbol: str, threshold: float = 0.05) -> go.Figure:
    """Daily sentiment score trend with outer-margin zone labels (no data collisions)."""
    fig = go.Figure()

    if sentiment_df.empty:
        fig.add_annotation(
            text="No dated text records available for this selection.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(color=PALETTE["muted"], size=13),
        )
        return _base_layout(fig, height=310, top=16, bottom=44, show_legend=False)

    daily = (
        sentiment_df.groupby("Display_Date")["Sentiment_Score"]
        .mean()
        .reset_index()
        .sort_values("Display_Date")
    )

    fig.add_hrect(y0=threshold, y1=1.08, fillcolor="rgba(63,185,80,0.06)", line_width=0)
    fig.add_hrect(y0=-1.08, y1=-threshold, fillcolor="rgba(248,81,73,0.06)", line_width=0)
    fig.add_hline(y=threshold, line_dash="dash", line_width=1, line_color="rgba(63,185,80,0.55)")
    fig.add_hline(y=-threshold, line_dash="dash", line_width=1, line_color="rgba(248,81,73,0.55)")
    fig.add_hline(y=0, line_dash="dot", line_width=1, line_color="rgba(139,148,158,0.40)")

    # Place zone labels safely in the right outer margin so they never hit data markers
    fig.add_annotation(
        xref="paper", yref="y", x=1.02, y=threshold,
        text=f"Positive (&ge;+{threshold:.2f})",
        showarrow=False, xanchor="left", yanchor="bottom",
        font=dict(color=PALETTE["green"], size=10.5),
    )
    fig.add_annotation(
        xref="paper", yref="y", x=1.02, y=-threshold,
        text=f"Negative (&le;-{threshold:.2f})",
        showarrow=False, xanchor="left", yanchor="top",
        font=dict(color=PALETTE["red"], size=10.5),
    )

    fig.add_trace(
        go.Scatter(
            x=daily["Display_Date"],
            y=daily["Sentiment_Score"],
            mode="lines+markers",
            name="Mean daily score",
            line=dict(color=PALETTE["blue"], width=2),
            marker=dict(
                size=7,
                line=dict(width=1, color=PALETTE["surface"]),
                color=[
                    PALETTE["green"] if s >= threshold else PALETTE["red"] if s <= -threshold else PALETTE["amber"]
                    for s in daily["Sentiment_Score"]
                ],
            ),
        )
    )

    fig = _base_layout(fig, height=320, top=16, bottom=66, right=108, legend_y=-0.22)
    fig.update_yaxes(title_text="Score", range=[-1.08, 1.08])
    return fig


def plot_sentiment_distribution(sentiment_df: pd.DataFrame) -> go.Figure:
    """Class breakdown bar chart with headroom so outside labels never clip."""
    counts = (
        sentiment_df["Sentiment"]
        .value_counts()
        .reindex(["Positive", "Neutral", "Negative"], fill_value=0)
    )
    total = max(1, int(counts.sum()))
    pcts = (counts / total * 100.0).round(1)
    y_top = max(100.0, float(pcts.max()) * 1.25)

    fig = go.Figure(
        data=[
            go.Bar(
                x=["Positive", "Neutral", "Negative"],
                y=pcts.values,
                text=[f"{p:.1f}%  (n={c})" for p, c in zip(pcts.values, counts.values)],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(color=PALETTE["text"], size=11.5),
                marker_color=[PALETTE["green"], PALETTE["amber"], PALETTE["red"]],
                marker_line_width=0,
                width=0.52,
            )
        ]
    )
    fig = _base_layout(fig, height=320, top=22, bottom=50, show_legend=False)
    fig.update_yaxes(title_text="Share (%)", range=[0, min(122.0, y_top)])
    return fig


def plot_price_sentiment_overlay(model_df: pd.DataFrame, symbol: str, currency: str = "USD") -> go.Figure:
    """Dual-axis closing price and temporally aligned sentiment bars."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Scatter(
            x=model_df["Date"],
            y=model_df["Close"],
            mode="lines",
            name="Close price",
            line=dict(color=PALETTE["blue"], width=2),
        ),
        secondary_y=False,
    )

    bar_colors = [
        "rgba(63, 185, 80, 0.72)" if s > 0 else "rgba(248, 81, 73, 0.72)" if s < 0 else "rgba(110, 118, 129, 0.35)"
        for s in model_df["Sentiment_Score"]
    ]
    fig.add_trace(
        go.Bar(
            x=model_df["Date"],
            y=model_df["Sentiment_Score"],
            name="Aligned sentiment",
            marker_color=bar_colors,
            marker_line_width=0,
        ),
        secondary_y=True,
    )

    fig = _base_layout(fig, height=370, top=18, bottom=78, right=56, legend_y=-0.18)
    fig.update_yaxes(title_text=f"Price ({currency})", secondary_y=False)
    fig.update_yaxes(title_text="Sentiment", range=[-1.1, 1.1], secondary_y=True, showgrid=False)
    return fig


def plot_training_loss(history_dict: Dict[str, Dict[str, List[float]]]) -> go.Figure:
    """Training and validation MSE curves for both LSTM models."""
    fig = go.Figure()

    h_hist = history_dict.get("hybrid", {})
    p_hist = history_dict.get("price_only", {})

    if "loss" in h_hist:
        fig.add_trace(
            go.Scatter(
                x=list(range(1, len(h_hist["loss"]) + 1)),
                y=h_hist["loss"],
                mode="lines",
                name="Hybrid train",
                line=dict(color=PALETTE["blue"], width=2),
            )
        )
    if "val_loss" in h_hist:
        fig.add_trace(
            go.Scatter(
                x=list(range(1, len(h_hist["val_loss"]) + 1)),
                y=h_hist["val_loss"],
                mode="lines",
                name="Hybrid val",
                line=dict(color=PALETTE["blue"], width=1.6, dash="dash"),
            )
        )
    if "loss" in p_hist:
        fig.add_trace(
            go.Scatter(
                x=list(range(1, len(p_hist["loss"]) + 1)),
                y=p_hist["loss"],
                mode="lines",
                name="Price-only train",
                line=dict(color=PALETTE["amber"], width=1.8),
            )
        )
    if "val_loss" in p_hist:
        fig.add_trace(
            go.Scatter(
                x=list(range(1, len(p_hist["val_loss"]) + 1)),
                y=p_hist["val_loss"],
                mode="lines",
                name="Price-only val",
                line=dict(color=PALETTE["amber"], width=1.4, dash="dash"),
            )
        )

    fig = _base_layout(fig, height=340, top=18, bottom=82, legend_y=-0.22)
    fig.update_xaxes(title_text="Epoch")
    fig.update_yaxes(title_text="MSE (scaled)")
    return fig


def plot_actual_vs_predicted(predictions_df: pd.DataFrame, symbol: str, currency: str = "USD") -> go.Figure:
    """Chronological out-of-sample comparison across all evaluated models."""
    fig = go.Figure()

    styles = [
        ("Actual Price", PALETTE["text"], 2.3, "solid"),
        ("Hybrid LSTM", PALETTE["blue"], 1.9, "solid"),
        ("Price-Only LSTM", PALETTE["teal"], 1.6, "dash"),
        ("Random Forest", PALETTE["amber"], 1.5, "dot"),
        ("Naive Baseline", PALETTE["gray"], 1.4, "dashdot"),
    ]
    for col, color, width, dash in styles:
        if col in predictions_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=predictions_df["Date"],
                    y=predictions_df[col],
                    mode="lines",
                    name=col,
                    line=dict(color=color, width=width, dash=dash),
                )
            )

    fig = _base_layout(fig, height=400, top=18, bottom=84, legend_y=-0.16)
    fig.update_yaxes(title_text=f"Price ({currency})")
    return fig


def plot_model_error_comparison(metrics_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart of MAE and RMSE with outer labels and extra y headroom."""
    max_val = float(max(metrics_df["MAE"].max(), metrics_df["RMSE"].max(), 1.0))

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=metrics_df["Model"],
            y=metrics_df["MAE"],
            name="MAE",
            marker_color=PALETTE["blue"],
            text=[f"{v:.2f}" for v in metrics_df["MAE"]],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=PALETTE["text"], size=11),
            marker_line_width=0,
        )
    )
    fig.add_trace(
        go.Bar(
            x=metrics_df["Model"],
            y=metrics_df["RMSE"],
            name="RMSE",
            marker_color=PALETTE["slate"],
            text=[f"{v:.2f}" for v in metrics_df["RMSE"]],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(color=PALETTE["text"], size=11),
            marker_line_width=0,
        )
    )
    fig = _base_layout(fig, height=340, top=24, bottom=82, legend_y=-0.22)
    fig.update_layout(barmode="group", bargap=0.28, bargroupgap=0.08)
    fig.update_yaxes(title_text="Error (price units)", range=[0, max_val * 1.24])
    return fig


def plot_residuals(dates: pd.Series, residuals: np.ndarray, currency: str = "USD") -> go.Figure:
    """Hybrid LSTM prediction residuals (actual - predicted) over the test window."""
    colors = [
        "rgba(63, 185, 80, 0.72)" if r >= 0 else "rgba(248, 81, 73, 0.72)"
        for r in residuals
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                x=dates,
                y=residuals,
                name="Actual - Predicted",
                marker_color=colors,
                marker_line_width=0,
            )
        ]
    )
    fig.add_hline(y=0, line_color=PALETTE["muted"], line_width=1)
    fig = _base_layout(fig, height=290, top=16, bottom=64, show_legend=False)
    fig.update_yaxes(title_text=f"Error ({currency})")
    return fig
