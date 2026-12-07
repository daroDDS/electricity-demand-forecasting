"""
Model 1 — Seasonal-naive baseline.

Forecast for step k (k = 0..H-1) from origin t:
    y_hat[t + k] = y[t + k - period]      (same time, one period earlier)
For H <= period every value used is already observed at time t, so there is no leakage.
"""

import numpy as np


def seasonal_naive(y: np.ndarray, origins: np.ndarray, period: int, horizon: int) -> np.ndarray:
    k = np.arange(horizon)
    idx = origins[:, None] - period + (k % period)    # k % period also handles horizon > period
    return y[idx]
