"""
src/chart.py — Plotly chart builders for Ticker-Teller

Responsible only for visualization.

Charts:
    • Price history
    • Test predictions
    • Future forecast
    • Monte-Carlo uncertainty band
    • Volume subplot
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ─────────────────────────────────────────────────────────────
# Shared Plotly theme
# ─────────────────────────────────────────────────────────────

_LAYOUT_BASE = dict(
    template="plotly_dark",
    paper_bgcolor="#0b1120",
    plot_bgcolor="#0b1120",
    hovermode="x unified",
    font=dict(
        family="DM Mono, monospace",
        color="#e2e8f0",
        size=12
    ),
    legend=dict(
        bgcolor="#111827",
        bordercolor="#1e3a5f",
        borderwidth=1,
        font=dict(
            family="DM Mono",
            color="#e2e8f0",
            size=11
        )
    )
)

_AXIS_STYLE = dict(
    gridcolor="#1e3a5f",
    zerolinecolor="#1e3a5f"
)


# ─────────────────────────────────────────────────────────────
# Price + Volume Chart
# ─────────────────────────────────────────────────────────────

def build_price_chart(
    df_raw: pd.DataFrame,
    test_idx: pd.DatetimeIndex,
    actual_prices: np.ndarray,
    pred_prices: np.ndarray,
    future_dates: pd.DatetimeIndex,
    future_means: list[float],
    future_stds: list[float],
) -> go.Figure:
    """
    Build the main stock chart.

    Layout
    ------
    Row 1:
        Historical prices
        Test predictions
        Future forecast
        Monte-Carlo uncertainty band

    Row 2:
        Volume bars
    """

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.72, 0.28],
        subplot_titles=("Price & Forecast", "Volume"),
    )

    # ─────────────────────────────────────────────────────────
    # Historical close
    # ─────────────────────────────────────────────────────────

    fig.add_trace(
        go.Scatter(
            x=df_raw.index,
            y=df_raw["Close"],
            mode="lines",
            name="Historical",
            line=dict(color="#38bdf8", width=1.6),
        ),
        row=1,
        col=1,
    )

    # ─────────────────────────────────────────────────────────
    # Test actual values
    # ─────────────────────────────────────────────────────────

    fig.add_trace(
        go.Scatter(
            x=test_idx,
            y=actual_prices,
            mode="lines",
            name="Actual (Test)",
            line=dict(color="#7dd3fc", width=1),
        ),
        row=1,
        col=1,
    )

    # ─────────────────────────────────────────────────────────
    # Test predictions
    # ─────────────────────────────────────────────────────────

    fig.add_trace(
        go.Scatter(
            x=test_idx,
            y=pred_prices,
            mode="lines",
            name="Predicted (Test)",
            line=dict(color="#f472b6", dash="dash", width=1.6),
        ),
        row=1,
        col=1,
    )

    # ─────────────────────────────────────────────────────────
    # Future forecast
    # ─────────────────────────────────────────────────────────

    fig.add_trace(
        go.Scatter(
            x=future_dates,
            y=future_means,
            mode="lines",
            name="Forecast",
            line=dict(color="#4ade80", width=3),
        ),
        row=1,
        col=1,
    )

    # Next prediction marker

    if len(future_means) > 0:
        fig.add_trace(
            go.Scatter(
                x=[future_dates[0]],
                y=[future_means[0]],
                mode="markers",
                name="Next Prediction",
                marker=dict(size=10, color="#facc15"),
            ),
            row=1,
            col=1,
        )

    # ─────────────────────────────────────────────────────────
    # Uncertainty band
    # ─────────────────────────────────────────────────────────

    upper = [m + s for m, s in zip(future_means, future_stds)]
    lower = [m - s for m, s in zip(future_means, future_stds)]

    fig.add_trace(
        go.Scatter(
            x=list(future_dates) + list(future_dates)[::-1],
            y=upper + lower[::-1],
            fill="toself",
            fillcolor="rgba(74,222,128,0.15)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="Uncertainty",
        ),
        row=1,
        col=1,
    )

    # ─────────────────────────────────────────────────────────
    # Volume bars
    # ─────────────────────────────────────────────────────────

    colors = np.where(
        df_raw["Close"] >= df_raw["Open"],
        "#4ade80",
        "#f87171",
    )

    fig.add_trace(
        go.Bar(
            x=df_raw.index,
            y=df_raw["Volume"],
            marker_color=colors,
            name="Volume",
            opacity=0.65,
        ),
        row=2,
        col=1,
    )

    # ─────────────────────────────────────────────────────────
    # Layout
    # ─────────────────────────────────────────────────────────

    fig.update_layout(
        height=700,
        margin=dict(l=20, r=20, t=40, b=20),
        **_LAYOUT_BASE,
    )

    fig.update_xaxes(
        rangeslider_visible=False,
        tickfont=dict(color="#e2e8f0", size=11),
        **_AXIS_STYLE,
    )

    fig.update_yaxes(
        tickfont=dict(color="#e2e8f0", size=11),
        **_AXIS_STYLE,
    )

    # Fix subplot title color
    for annotation in fig.layout.annotations:
        annotation.font = dict(
            color="#e2e8f0",
            family="DM Mono",
            size=12,
        )

    return fig