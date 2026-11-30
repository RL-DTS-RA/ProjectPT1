"""Shared forecasting protocol so every model (local or Colab) is scored identically.

Series   : data/processed/<trace>/load_5min.csv, column cpu_demand (original units)
Split    : chronological, first 80% train / last 20% test, no shuffling
Task     : rolling forecasts made at every test time t for t+h, h in HORIZONS (5-min steps);
           models may use all observations up to t (no refitting required)
Metrics  : MAE, RMSE, R2 in original units, plus nMAE / nRMSE = metric / std(train) so traces compare
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HORIZONS = (1, 12)          # 5 minutes and 1 hour ahead
TRAIN_FRAC = 0.8
DAY = 288                   # 5-min bins per day


def load_series(trace: str) -> np.ndarray:
    df = pd.read_csv(ROOT / "data" / "processed" / trace / "load_5min.csv")
    return df["cpu_demand"].to_numpy(dtype=float)


def split_index(n: int) -> int:
    return int(n * TRAIN_FRAC)


def targets(y: np.ndarray, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Forecast origins t (indices in the test part with t+h inside the series) and their targets y[t+h]."""
    s = split_index(len(y))
    origins = np.arange(s - 1, len(y) - h)       # first forecast made at the last train point
    return origins, y[origins + h]


def score(y_true: np.ndarray, y_pred: np.ndarray, train_std: float) -> dict:
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    r2 = float(1 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2))
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "nMAE": mae / train_std, "nRMSE": rmse / train_std}
