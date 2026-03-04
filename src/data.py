"""
src/data.py — Data ingestion and feature engineering

Responsibilities
----------------
• Download historical market data
• Add technical indicators
• Build LSTM input sequences
• Split dataset into train/val/test
• Handle scaling + inverse transforms
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st

from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler


# ─────────────────────────────────────────────────────────────
# Model features
# ─────────────────────────────────────────────────────────────

FEATURE_COLS = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "SMA_10",
    "SMA_50",
    "RSI",
]

CLOSE_IDX = 3


# ─────────────────────────────────────────────────────────────
# Data Fetching
# ─────────────────────────────────────────────────────────────

@st.cache_data(ttl=3600)
def fetch_data(ticker: str, period_days: int) -> pd.DataFrame | None:
    """
    Fetch OHLCV market data from Yahoo Finance.

    Cached for 1 hour to avoid repeated API calls.

    Returns
    -------
    pd.DataFrame | None
    """

    end_date = datetime.utcnow()
    start_date = end_date - timedelta(days=period_days)

    try:
        df = yf.download(
            ticker,
            start=start_date,
            end=end_date,
            progress=False,
            auto_adjust=False,
        )

        if df.empty:
            return None

        # flatten multi-index if present
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df.dropna()

        # ensure business-day frequency
        df = df.asfreq("B").ffill()

        return df

    except Exception as e:
        print(f"Data fetch failed: {e}")
        return None


# ─────────────────────────────────────────────────────────────
# Technical Indicators
# ─────────────────────────────────────────────────────────────

def add_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add SMA and RSI indicators.
    """

    df = df.copy()

    # Moving averages
    df["SMA_10"] = df["Close"].rolling(10).mean()
    df["SMA_50"] = df["Close"].rolling(50).mean()

    # RSI
    delta = df["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / avg_loss

    df["RSI"] = 100 - (100 / (1 + rs))

    return df.dropna()


# ─────────────────────────────────────────────────────────────
# Sequence Builder
# ─────────────────────────────────────────────────────────────

def build_sequences(
    scaled_data: np.ndarray,
    seq_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert time series to LSTM sliding windows.

    Returns
    -------
    X : (samples, seq_length, features)
    y : (samples,)
    """

    X, y = [], []

    for i in range(seq_length, len(scaled_data)):
        X.append(scaled_data[i - seq_length:i])
        y.append(scaled_data[i, CLOSE_IDX])

    return np.array(X), np.array(y)


# ─────────────────────────────────────────────────────────────
# Dataset Split
# ─────────────────────────────────────────────────────────────

def split_data(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
):
    """
    Split dataset into train / validation / test.

    Returns
    -------
    (X_train, y_train),
    (X_val, y_val),
    (X_test, y_test),
    split_idx,
    val_idx
    """

    n = len(X)

    val_idx = int(train_ratio * n)
    split_idx = int((train_ratio + val_ratio) * n)

    min_samples = 30

    if (split_idx - val_idx) < min_samples:
        val_idx = max(0, split_idx - min_samples)

    if (n - split_idx) < min_samples:
        split_idx = max(val_idx + min_samples, n - min_samples)

    X_train, y_train = X[:val_idx], y[:val_idx]
    X_val, y_val = X[val_idx:split_idx], y[val_idx:split_idx]
    X_test, y_test = X[split_idx:], y[split_idx:]

    return (
        (X_train, y_train),
        (X_val, y_val),
        (X_test, y_test),
        split_idx,
        val_idx,
    )


# ─────────────────────────────────────────────────────────────
# Inverse Scaling
# ─────────────────────────────────────────────────────────────

def inverse_close(
    values: np.ndarray,
    scaler: MinMaxScaler,
    n_features: int,
) -> np.ndarray:
    """
    Convert scaled Close values back to real prices.
    """

    dummy = np.zeros((len(values), n_features))

    dummy[:, CLOSE_IDX] = values

    return scaler.inverse_transform(dummy)[:, CLOSE_IDX]