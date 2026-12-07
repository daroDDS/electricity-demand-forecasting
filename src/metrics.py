"""
Evaluation metrics, always computed in ORIGINAL units (after inverse scaling).

y_true, y_pred: arrays of shape (N_origins, HORIZON).
Horizon "1h" = average error over steps 1..6, "6h" over 1..36, "24h" over 1..144.
"""

import numpy as np
import pandas as pd

from src.config import HORIZONS


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def smape(y, p):
    # Symmetric MAPE in %, range 0-200. Safe here: demand never approaches 0 (min ~36,800).
    return float(100 * np.mean(2 * np.abs(y - p) / (np.abs(y) + np.abs(p))))


def horizon_table(y_true: np.ndarray, y_pred: np.ndarray, name: str, split: str) -> pd.DataFrame:
    rows = []
    for h_name, h in HORIZONS.items():
        yt, yp = y_true[:, :h], y_pred[:, :h]
        rows.append({"model": name, "split": split, "horizon": h_name,
                     "MAE": mae(yt, yp), "RMSE": rmse(yt, yp), "sMAPE": smape(yt, yp)})
    return pd.DataFrame(rows)


def per_step_mae(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """MAE at each individual step 1..HORIZON: shows how error grows with lead time."""
    return np.mean(np.abs(y_true - y_pred), axis=0)
