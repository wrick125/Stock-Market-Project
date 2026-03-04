"""
src/model.py — LSTM model, datasets, training, and forecasting
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import streamlit as st

from torch.utils.data import Dataset, DataLoader


# ─────────────────────────────────────────────────────────────
# Dataset wrapper
# ─────────────────────────────────────────────────────────────

class StockDataset(Dataset):
    """
    Wrap numpy arrays into a PyTorch dataset.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):

        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ─────────────────────────────────────────────────────────────
# DataLoaders
# ─────────────────────────────────────────────────────────────

def make_loaders(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    batch_size: int = 32,
):

    train_loader = DataLoader(
        StockDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=False,
    )

    val_loader = DataLoader(
        StockDataset(X_val, y_val),
        batch_size=batch_size,
        shuffle=False,
    )

    test_loader = DataLoader(
        StockDataset(X_test, y_test),
        batch_size=batch_size,
        shuffle=False,
    )

    return train_loader, val_loader, test_loader


# ─────────────────────────────────────────────────────────────
# LSTM Model
# ─────────────────────────────────────────────────────────────

class LSTMModel(nn.Module):

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):

        h0 = torch.zeros(
            self.num_layers,
            x.size(0),
            self.hidden_size,
            device=x.device,
        )

        c0 = torch.zeros(
            self.num_layers,
            x.size(0),
            self.hidden_size,
            device=x.device,
        )

        out, _ = self.lstm(x, (h0, c0))

        out = out[:, -1, :]

        out = self.dropout(out)

        return self.fc(out)


# ─────────────────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────────────────

def train_model(
    train_loader: DataLoader,
    val_loader: DataLoader,
    input_size: int,
    epochs: int,
    patience: int,
    device: torch.device,
):

    model = LSTMModel(input_size=input_size).to(device)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5
    )

    best_val_loss = float("inf")

    best_state = None

    patience_counter = 0

    progress = st.progress(0)

    status = st.empty()

    for epoch in range(epochs):

        # ───────────────
        # Training
        # ───────────────

        model.train()

        train_loss = 0.0

        for X_batch, y_batch in train_loader:

            X_batch = X_batch.to(device)

            y_batch = y_batch.to(device)

            optimizer.zero_grad()

            outputs = model(X_batch)

            loss = criterion(outputs, y_batch)

            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # ───────────────
        # Validation
        # ───────────────

        model.eval()

        val_loss = 0.0

        with torch.no_grad():

            for X_batch, y_batch in val_loader:

                X_batch = X_batch.to(device)

                y_batch = y_batch.to(device)

                preds = model(X_batch)

                val_loss += criterion(preds, y_batch).item()

        val_loss /= len(val_loader)

        scheduler.step(val_loss)

        progress.progress((epoch + 1) / epochs)

        status.markdown(
            f"""
            **Epoch {epoch+1}/{epochs}**

            Train Loss: `{train_loss:.5f}`  
            Val Loss: `{val_loss:.5f}`
            """
        )

        # Early stopping

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_state = model.state_dict()

            patience_counter = 0

        else:

            patience_counter += 1

            if patience_counter >= patience:

                st.warning(f"Early stopping at epoch {epoch+1}")

                break

    if best_state is not None:

        model.load_state_dict(best_state)

    return model


# ─────────────────────────────────────────────────────────────
# Test predictions
# ─────────────────────────────────────────────────────────────

def predict_test_set(
    model: LSTMModel,
    test_loader: DataLoader,
    device: torch.device,
):

    model.eval()

    preds = []

    actuals = []

    with torch.no_grad():

        for X_batch, y_batch in test_loader:

            X_batch = X_batch.to(device)

            outputs = model(X_batch)

            preds.extend(outputs.cpu().numpy().flatten())

            actuals.extend(y_batch.numpy().flatten())

    return np.array(preds), np.array(actuals)


# ─────────────────────────────────────────────────────────────
# Monte Carlo Forecast
# ─────────────────────────────────────────────────────────────

def monte_carlo_forecast(
    model: LSTMModel,
    scaled_data: np.ndarray,
    seq_length: int,
    forecast_days: int,
    device: torch.device,
    n_samples: int = 50,
):

    last_seq = scaled_data[-seq_length:].reshape(1, seq_length, -1)

    cur_input = torch.from_numpy(last_seq).float().to(device)

    results = []

    for _ in range(forecast_days):

        samples = []

        model.train()  # keep dropout active

        for _ in range(n_samples):

            with torch.no_grad():

                pred = model(cur_input).cpu().numpy().flatten()[0]

                samples.append(pred)

        mean_pred = float(np.mean(samples))

        std_pred = float(np.std(samples))

        results.append({
            "mean": mean_pred,
            "std": std_pred
        })

        next_seq = np.roll(last_seq[0].copy(), -1, axis=0)

        next_seq[-1, 3] = mean_pred

        last_seq = next_seq.reshape(1, seq_length, -1)

        cur_input = torch.from_numpy(last_seq).float().to(device)

    return results