"""
Phase 3 — Leak-free preprocessing shared by ALL models.

Pipeline:
    load_raw -> add calendar features -> chronological split by day
    -> fit scaler on TRAIN rows only -> scale -> forecast origins per split

Conventions (important, used everywhere):
    An "origin" is an integer position t in the series.
    - context  = positions [t - L, t)        (the past the model may see)
    - target   = positions [t, t + HORIZON)  (what it must predict)
    A window belongs to a split if ALL its target positions are inside that split.
    The context may reach back into the previous split: that is legitimate,
    because in real operation past observations are always available.
"""

import json

import numpy as np
import pandas as pd

from src import config as C
from src.data.load import PROJECT_ROOT, load_raw


# ---------------------------------------------------------------- features
def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    minute_of_day = out.index.hour * 60 + out.index.minute
    out["hour_sin"] = np.sin(2 * np.pi * minute_of_day / 1440)
    out["hour_cos"] = np.cos(2 * np.pi * minute_of_day / 1440)
    dow = out.index.dayofweek
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    out["is_ramadan"] = ((out.index >= C.RAMADAN_START) & (out.index < C.RAMADAN_END)).astype(float)
    return out


# ------------------------------------------------------------------- split
def split_boundaries(index: pd.DatetimeIndex) -> dict:
    """Split by whole calendar days so no day is cut in half."""
    days = index.normalize().unique()
    n_train = round(len(days) * C.TRAIN_FRAC)
    n_val = round(len(days) * C.VAL_FRAC)
    train_end, val_end = days[n_train], days[n_train + n_val]
    end = index[-1] + pd.Timedelta("10min")
    return {"train": (index[0], train_end), "val": (train_end, val_end), "test": (val_end, end)}


# ------------------------------------------------------------------ scaling
class StandardScaler:
    """z = (x - mean) / std, statistics computed on training rows only."""

    def fit(self, df: pd.DataFrame, cols):
        self.mean = df[cols].mean()
        self.std = df[cols].std()
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        cols = self.mean.index
        out[cols] = (out[cols] - self.mean) / self.std
        return out

    def inverse_target(self, z: np.ndarray) -> np.ndarray:
        return z * self.std[C.TARGET] + self.mean[C.TARGET]


# ------------------------------------------------------------------ origins
def make_origins(index: pd.DatetimeIndex, start, end, stride: int) -> np.ndarray:
    """Origins whose full target lies in [start, end) and with MAX_CONTEXT history available."""
    pos_start, pos_end = index.searchsorted(start), index.searchsorted(end)
    first = max(pos_start, C.MAX_CONTEXT)
    last = pos_end - C.HORIZON                       # last origin whose target still fits
    return np.arange(first, last + 1, stride)


def gather(values: np.ndarray, origins: np.ndarray, offset: int, length: int) -> np.ndarray:
    """values[t + offset : t + offset + length] for every origin t -> (N, length, ...)."""
    idx = origins[:, None] + offset + np.arange(length)
    return values[idx]


# ------------------------------------------------------------- one call API
def build(train_stride: int = 1, eval_stride: int = C.EVAL_STRIDE, save_info: bool = False) -> dict:
    raw = add_calendar_features(load_raw())
    bounds = split_boundaries(raw.index)

    train_rows = raw.loc[bounds["train"][0]: bounds["train"][1] - pd.Timedelta("10min")]
    scaler = StandardScaler().fit(train_rows, [C.TARGET] + C.WEATHER_FEATURES)
    scaled = scaler.transform(raw)

    origins = {
        "train": make_origins(raw.index, *bounds["train"], stride=train_stride),
        "val": make_origins(raw.index, *bounds["val"], stride=eval_stride),
        "test": make_origins(raw.index, *bounds["test"], stride=eval_stride),
    }

    data = {
        "index": raw.index,
        "y_raw": raw[C.TARGET].to_numpy(np.float32),          # original units, for metrics
        "y": scaled[C.TARGET].to_numpy(np.float32),           # scaled, for models
        "weather": scaled[C.WEATHER_FEATURES].to_numpy(np.float32),
        "calendar": scaled[C.CALENDAR_FEATURES].to_numpy(np.float32),
        "scaler": scaler,
        "bounds": bounds,
        "origins": origins,
    }

    if save_info:
        info = {
            "splits": {k: {"start": str(a), "end_exclusive": str(b),
                           "days": int((b - a) / pd.Timedelta("1D"))} for k, (a, b) in bounds.items()},
            "n_origins": {k: int(len(v)) for k, v in origins.items()},
            "train_stride": train_stride, "eval_stride": eval_stride,
            "scaler_mean": scaler.mean.round(4).to_dict(),
            "scaler_std": scaler.std.round(4).to_dict(),
        }
        path = PROJECT_ROOT / "results" / "split_info.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(info, indent=2))
        print(json.dumps(info, indent=2))
    return data
