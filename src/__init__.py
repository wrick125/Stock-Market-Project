"""
src — internal package for the Ticker-Teller stock forecasting application.

This package contains all core modules used by the Streamlit app:

Modules
-------
data.py
    Data fetching, preprocessing, feature engineering, and dataset preparation.

model.py
    LSTM neural network architecture, PyTorch dataset wrappers, training loop,
    and inference utilities.

chart.py
    Plotly chart builders for price visualization and forecast rendering.

ui.py
    Streamlit UI components, sidebar widgets, CSS styling, and reusable layout
    helpers.

The goal of this package structure is to keep the Streamlit entrypoint (app.py)
clean and focused only on orchestration.
"""

__all__ = [
    "data",
    "model",
    "chart",
    "ui",
]

__version__ = "2.0.0"
__author__ = "Ticker-Teller AI"