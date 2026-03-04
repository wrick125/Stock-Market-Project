"""
app.py — Ticker-Teller
Run with:
    streamlit run app.py
"""

import numpy as np
import pandas as pd
import torch
import streamlit as st
import yfinance as yf

from sklearn.preprocessing import MinMaxScaler

from src.data import (
    fetch_data,
    add_technical_features,
    build_sequences,
    split_data,
    inverse_close,
    FEATURE_COLS,
)

from src.model import (
    make_loaders,
    train_model,
    predict_test_set,
    monte_carlo_forecast,
)

from src.chart import build_price_chart

from src.ui import (
    inject_css,
    render_header,
    render_sidebar,
    section_header,
    signal_badge,
    split_pills,
    render_about_tab,
)

# ─────────────────────────────────────────────
# Streamlit page config
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="Ticker-Teller",
    page_icon="📈",
    layout="wide",
)

inject_css()
render_header()

cfg = render_sidebar()

# ─────────────────────────────────────────────
# Market Snapshot
# ─────────────────────────────────────────────

def market_snapshot():

    tickers = ["AAPL", "MSFT", "TSLA", "NVDA", "AMZN"]

    try:
        data = yf.download(tickers, period="2d", progress=False)["Close"]

        cols = st.columns(len(tickers))

        for i, t in enumerate(tickers):

            today = float(data[t].iloc[-1])
            prev = float(data[t].iloc[-2])

            pct = (today - prev) / prev * 100

            cols[i].metric(t, f"${today:.2f}", f"{pct:+.2f}%")

    except Exception:
        pass


section_header("Market Snapshot")
market_snapshot()

# ─────────────────────────────────────────────
# Run Analysis
# ─────────────────────────────────────────────

if st.button(
    f"🚀 Run Analysis for {cfg['ticker']}",
    use_container_width=True,
):

    ticker = cfg["ticker"]
    period = cfg["period"]
    seq_length = cfg["seq_length"]
    forecast_days = cfg["forecast_days"]
    epochs = cfg["epochs"]
    patience = cfg["patience"]

    if not ticker:
        st.error("Please enter a ticker.")
        st.stop()

    # ─────────────────────────────────────────
    # Fetch Data
    # ─────────────────────────────────────────

    with st.spinner("Downloading market data..."):

        df_raw = fetch_data(ticker, period)

    if df_raw is None or df_raw.empty:

        st.error("Invalid ticker or no data found.")

        st.stop()

    st.success(f"{len(df_raw)} trading days loaded")

    # ─────────────────────────────────────────
    # Feature Engineering
    # ─────────────────────────────────────────

    df = add_technical_features(df_raw)

    df = df.dropna(subset=FEATURE_COLS)[FEATURE_COLS]

    if len(df) < seq_length + 20:

        st.error("Not enough data for training")

        st.stop()

    # ─────────────────────────────────────────
    # Scaling
    # ─────────────────────────────────────────

    scaler = MinMaxScaler()

    scaled_data = scaler.fit_transform(df)

    X, y = build_sequences(scaled_data, seq_length)

    (X_train, y_train), (X_val, y_val), (X_test, y_test), split, val_split = split_data(
        X, y
    )

    train_loader, val_loader, test_loader = make_loaders(
        X_train, y_train, X_val, y_val, X_test, y_test
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ─────────────────────────────────────────
    # Train Model
    # ─────────────────────────────────────────

    section_header("Model Training")

    model = train_model(
        train_loader,
        val_loader,
        input_size=len(FEATURE_COLS),
        epochs=epochs,
        patience=patience,
        device=device,
    )

    # ─────────────────────────────────────────
    # Predictions
    # ─────────────────────────────────────────

    preds_scaled, actuals_scaled = predict_test_set(
        model,
        test_loader,
        device,
    )

    pred_prices = inverse_close(
        preds_scaled,
        scaler,
        len(FEATURE_COLS),
    )

    actual_prices = inverse_close(
        actuals_scaled,
        scaler,
        len(FEATURE_COLS),
    )

    # ─────────────────────────────────────────
    # Monte Carlo Forecast
    # ─────────────────────────────────────────

    mc_raw = monte_carlo_forecast(
        model,
        scaled_data,
        seq_length,
        forecast_days,
        device,
    )

    future_dates = pd.date_range(
        start=df_raw.index[-1],
        periods=forecast_days + 1,
        freq="B",
    )[1:]

    price_range = df_raw["Close"].max() - df_raw["Close"].min()

    future_means = []
    future_stds = []

    for item in mc_raw:

        mean_price = inverse_close(
            np.array([item["mean"]]),
            scaler,
            len(FEATURE_COLS),
        )[0]

        future_means.append(float(mean_price))

        future_stds.append(float(item["std"] * price_range))

    # ─────────────────────────────────────────
    # Metrics
    # ─────────────────────────────────────────

    last_price = float(df_raw["Close"].iloc[-1])

    next_price = float(future_means[0])

    pct_change = (next_price - last_price) / last_price * 100

    volatility = float(df_raw["Close"].pct_change().std() * np.sqrt(252))

    correct = sum(
        1
        for i in range(1, len(pred_prices))
        if (pred_prices[i] - pred_prices[i - 1])
        * (actual_prices[i] - actual_prices[i - 1])
        > 0
    )

    dir_acc = (correct / (len(pred_prices) - 1)) * 100

    if pct_change > 1:

        signal = "STRONG BUY"
        badge = "badge-bull"

    elif pct_change > 0:

        signal = "BUY"
        badge = "badge-bull"

    elif pct_change < -1:

        signal = "STRONG SELL"
        badge = "badge-bear"

    else:

        signal = "HOLD"
        badge = "badge-neut"

    # ─────────────────────────────────────────
    # Summary
    # ─────────────────────────────────────────

    section_header("Summary")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Current Price", f"${last_price:.2f}")

    c2.metric(
        f"Forecast +{forecast_days}d",
        f"${next_price:.2f}",
        f"{pct_change:+.2f}%",
    )

    c3.metric("Directional Accuracy", f"{dir_acc:.1f}%")

    c4.metric("Annual Volatility", f"{volatility:.2%}")

    signal_badge(signal, badge)

    split_pills(val_split, split - val_split, len(X_test))

    # ─────────────────────────────────────────
    # Tabs
    # ─────────────────────────────────────────

    tab1, tab2, tab3 = st.tabs(
        ["Price Chart", "Model Performance", "About"]
    )

    # ─────────────────────────────────────────
    # Chart
    # ─────────────────────────────────────────

    with tab1:

        test_start = seq_length + split

        test_idx = df.index[
            test_start : test_start + len(actual_prices)
        ]

        fig = build_price_chart(
            df_raw,
            test_idx,
            actual_prices,
            pred_prices,
            future_dates,
            future_means,
            future_stds,
        )

        st.plotly_chart(fig, use_container_width=True)

        csv = df_raw.to_csv().encode("utf-8")

        st.download_button(
            "Download Historical Data",
            csv,
            f"{ticker}_data.csv",
        )

    # ─────────────────────────────────────────
    # Performance
    # ─────────────────────────────────────────

    with tab2:

        section_header("Test Performance")

        c1, c2, c3 = st.columns(3)

        c1.metric("Directional Accuracy", f"{dir_acc:.2f}%")

        c2.metric("Test Samples", len(pred_prices))

        c3.metric("Forecast Horizon", f"{forecast_days} days")

    # ─────────────────────────────────────────
    # About
    # ─────────────────────────────────────────

    with tab3:

        render_about_tab()