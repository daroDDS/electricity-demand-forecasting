"""
Multi-Horizon Electricity Demand Forecasting Using Deep Learning:
A Comparative Study of LSTM, PatchTST and Temporal Fusion Transformer on the Tetouan Dataset

Author: Daro Dieng SARR (DAUST) - Deep Learning final project (CS4212)

USAGE
    pip install -r requirements.txt
    python code.py

WHAT THIS SCRIPT DOES (everything, end to end)
    1. Reads the download link in dataset.csv, downloads the UCI "Power Consumption of Tetouan City"
       data into data/ (only the first time) and loads it
    2. Verifies and cleans the data (timestamps, duplicates, gaps, missing values, implausible columns)
    3. Exploratory analysis (seasonality, wind-speed anomaly, solar columns, autocorrelation, Ramadan)
    4. Leak-free preprocessing (chronological split by day, scaler fitted on training rows only,
       calendar features, forecast windows)
    5. Seasonal-naive baselines (daily and weekly period, chosen on validation)
    6. LSTM from scratch: numerical equivalence test against torch.nn.LSTM + speed benchmark
    7. Training of all deep models with 3 seeds each:
         - TFT learning-rate selection on validation (1e-3 vs 3e-4)
         - LSTM, PatchTST and TFT, history 24 h / 7 d, with / without past weather
         - RevIN ablation for the LSTM
    8. Final analysis: results tables (mean +/- std over seeds), error analysis, compute cost,
       TFT interpretability, and all figures used in the report

OUTPUTS (folder "outputs/" next to this file)
    outputs/log.txt                 full console output
    outputs/tables/*.csv            all result tables
    outputs/figures/*.png           all figures
    outputs/runs/<run>/             per-run metrics, training history, test forecasts
    outputs/checkpoints/*.pt        best model weights of each run

RUNTIME
    About 3.5 hours of training in total on the author's MacBook Pro M4 (Apple MPS GPU). A CUDA GPU is used
    automatically if present. On CPU only, expect considerably longer (the from-scratch LSTM
    with a 7-day history is the slowest part). The script is RESUMABLE: if it is interrupted,
    running it again skips every training run that already finished.

REPRODUCIBILITY NOTE
    Seeds are fixed (42, 1, 2), but GPU kernels (MPS/CUDA) are not bit-exact across hardware and
    library versions, so individual numbers can differ slightly from the report. Conclusions are
    drawn from means and standard deviations over three seeds for this reason.

AI DISCLOSURE
    A generative AI assistant, Claude (Anthropic), was used throughout this project as a tutor and
    technical assistant: to discuss and refine the research questions and experimental design, to
    explain the architectures, to draft and debug the code, to help interpret results, and to draft
    parts of the report.
"""

import hashlib
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

# =============================================================================
# 0. CONFIGURATION (every decision of the report is recorded here)
# =============================================================================
ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset.csv"                 # contains the download link of the data (or the data itself)
DATA_DIR = ROOT / "data"
RAW_NAME = "Tetuan City power consumption.csv"
DATA_URL = "https://archive.ics.uci.edu/static/public/849/power+consumption+of+tetouan+city.zip"
EXPECTED_SHA256 = "ca8b2f30cf07dd872cb7f2aa45dac110ee38dbe5fc5910a6ff4bcc530dae3a40"
OUT = ROOT / "outputs"
TABLES, FIGS, RUNS, CKPT = OUT / "tables", OUT / "figures", OUT / "runs", OUT / "checkpoints"

# Developer-only quick test (1 epoch, 2 batches). NOT used for the report; leave unset.
SMOKE = os.environ.get("TETOUAN_SMOKE") == "1"

SEEDS = [42, 1, 2]
STEPS_PER_HOUR, STEPS_PER_DAY = 6, 144
HORIZON = 144                                   # every model outputs 24 h = 144 steps
HORIZONS = {"1h": 6, "6h": 36, "24h": 144}      # scored on steps 1..h
CONTEXTS = {"24h": 144, "7d": 1008}             # history lengths (Experiment 2)
MAX_CONTEXT = max(CONTEXTS.values())            # same forecast origins for both histories
EVAL_STRIDE = STEPS_PER_HOUR                    # validation/test forecasts issued every hour
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15               # chronological split by whole days

TARGET = "total"
ZONE_COLS = ["zone_1", "zone_2", "zone_3"]
# wind_speed is excluded: two-level, physically implausible signal (see section 3)
WEATHER_FEATURES = ["temperature", "humidity", "general_diffuse_flows", "diffuse_flows"]
CALENDAR_FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_ramadan"]
# Ramadan in Morocco, 2017: began Saturday 27 May; Eid al-Fitr Monday 26 June (end exclusive)
RAMADAN_START, RAMADAN_END = pd.Timestamp("2017-05-27"), pd.Timestamp("2017-06-26")

# Shared training settings (identical for every deep model)
TRAIN = dict(epochs=60, batch=256, wd=1e-4, clip=1.0, patience=8, train_stride=1)
# Learning rates: LSTM default, PatchTST from its original code, TFT selected on validation
LR = {"lstm": 1e-3, "patchtst": 1e-4}
TFT_LR_CANDIDATES = [1e-3, 3e-4]
if SMOKE:
    TRAIN.update(epochs=1, patience=1)


# =============================================================================
# Utilities
# =============================================================================
class Tee:
    """Write console output to the terminal and to outputs/log.txt."""

    def __init__(self, path):
        self.file = open(path, "a", buffering=1, encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, s):
        self.stdout.write(s)
        self.file.write(s)

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def header(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78, flush=True)


def savefig(fig, name):
    fig.savefig(FIGS / name, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"   saved outputs/figures/{name}")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3})
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)


# =============================================================================
# 1-2. LOADING, VERIFICATION AND CLEANING
# =============================================================================
def clean_name(name):
    name = re.sub(r"\s+", " ", name.strip()).lower().replace(" ", "_")
    return name.replace("_power_consumption", "")          # zone_1_power_consumption -> zone_1


def resolve_dataset():
    """
    dataset.csv holds the link to the UCI data. This function returns the path of the actual data file:
      - dataset.csv itself if it already contains the data;
      - the CSV if it is already next to code.py or in data/ (e.g. downloaded by hand);
      - otherwise the UCI zip is downloaded from the link and extracted into data/.
    """
    import io
    import urllib.request
    import zipfile

    if not DATASET.exists():
        sys.exit(f"dataset.csv not found next to code.py ({DATASET})")
    text = DATASET.read_text(encoding="utf-8", errors="ignore")
    if text.lstrip().lower().startswith("datetime"):
        return DATASET                                           # dataset.csv is the data itself
    urls = re.findall(r"https?://\S+?\.zip", text) or [DATA_URL]
    for cand in [ROOT / RAW_NAME, DATA_DIR / RAW_NAME]:
        if cand.exists():
            print(f"Using local copy of the data: {cand}")
            return cand
    DATA_DIR.mkdir(exist_ok=True)
    print(f"Downloading the dataset from {urls[0]} ...", flush=True)
    payload, errors = None, []
    contexts = [None]
    try:
        import ssl
        import certifi                                           # optional: fixes certificates on some macOS Pythons
        contexts.append(ssl.create_default_context(cafile=certifi.where()))
    except ImportError:
        pass
    for ctx in contexts:
        try:
            with urllib.request.urlopen(urls[0], timeout=120, context=ctx) as r:
                payload = r.read()
            break
        except Exception as e:                                   # noqa: BLE001
            errors.append(repr(e))
    if payload is None:
        sys.exit("Automatic download failed: " + " | ".join(errors) + "\n"
                 f"Please download {urls[0]} by hand, unzip it, and put '{RAW_NAME}' next to code.py, then rerun.")
    extract_dataset(payload)
    return DATA_DIR / RAW_NAME


def extract_dataset(zip_bytes):
    import io
    import zipfile
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        member = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        (DATA_DIR / RAW_NAME).write_bytes(z.read(member))
    print(f"Extracted {member} -> data/{RAW_NAME}")


def load_and_clean():
    header("1. DATASET LOADING AND VERIFICATION")
    path = resolve_dataset()
    raw_bytes = path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    print(f"File: {path.name} ({len(raw_bytes) / 1e6:.3f} MB)  SHA-256: {sha}")
    print("   identical to the file used for the report" if sha == EXPECTED_SHA256 else
          "   WARNING: differs from the file used for the report (results may differ)")
    df = pd.read_csv(path)
    print(f"Raw shape (rows, columns): {df.shape}")
    print("Raw columns:", list(df.columns))
    df.columns = [clean_name(c) for c in df.columns]

    # --- timestamps: try both orders, keep the one that parses everything into a 10-min grid
    raw_ts = df["datetime"].astype(str)
    scores = {}
    for fmt in ["%m/%d/%Y %H:%M", "%d/%m/%Y %H:%M"]:
        ts = pd.to_datetime(raw_ts, format=fmt, errors="coerce")
        scores[fmt] = int(ts.isna().sum())
    fmt = min(scores, key=scores.get)
    print(f"Unparsed timestamps per format: {scores}  -> using {fmt}")
    df["datetime"] = pd.to_datetime(raw_ts, format=fmt)

    header("2. DATA CLEANING")
    n0 = len(df)
    df = df.sort_values("datetime")
    dup_rows = int(df.duplicated().sum())
    df = df.drop_duplicates()
    dup_ts = int(df["datetime"].duplicated().sum())
    df = df.drop_duplicates(subset="datetime", keep="first").set_index("datetime")
    grid = pd.date_range(df.index[0], df.index[-1], freq="10min")
    missing_ts = len(grid.difference(df.index))
    off_grid = int((df.index != df.index.floor("10min")).sum())
    df = df[df.index == df.index.floor("10min")].reindex(grid)
    missing_vals = int(df.isna().sum().sum())
    if missing_vals:                                         # short gaps only: time interpolation
        df = df.interpolate(method="time", limit_direction="both")
    print(f"Rows read: {n0:,} | duplicate rows removed: {dup_rows} | duplicate timestamps removed: {dup_ts}")
    print(f"Off-grid timestamps removed: {off_grid} | missing timestamps filled: {missing_ts} | "
          f"missing values interpolated: {missing_vals}")
    print(f"Period: {df.index[0]} -> {df.index[-1]}  ({df.index.normalize().nunique()} days, "
          f"{len(df):,} rows)")
    print(f"Course requirement (> 50,000 observations): {len(df) > 50_000}")
    neg = int((df.select_dtypes("number") < 0).sum().sum())
    print(f"Negative values: {neg}")

    df[TARGET] = df[ZONE_COLS].sum(axis=1)
    desc = df.describe(percentiles=[0.25, 0.5, 0.75]).T.round(3)
    print("\nNumeric summary (units undocumented):\n" + desc.to_string())
    share = (df[ZONE_COLS].sum() / df[TARGET].sum()).round(4)
    print("\nShare of total demand per zone:\n" + share.to_string())
    print("Correlation between zones:\n" + df[ZONE_COLS].corr().round(3).to_string())
    desc.to_csv(TABLES / "data_summary.csv")
    return df


# =============================================================================
# 3. EXPLORATORY ANALYSIS
# =============================================================================
def explore(df):
    header("3. EXPLORATORY ANALYSIS")
    y = df[TARGET]
    hour = df.index.hour + df.index.minute / 60

    monthly = df[ZONE_COLS + [TARGET]].resample("MS").mean().round(0)
    monthly.index = monthly.index.strftime("%b")
    print("Monthly mean demand:\n" + monthly.to_string())
    monthly.to_csv(TABLES / "eda_monthly_mean.csv")
    daily = df[ZONE_COLS + [TARGET]].resample("D").mean()
    fig, ax = plt.subplots(figsize=(12, 4))
    for c in ZONE_COLS + [TARGET]:
        ax.plot(daily.index, daily[c], label=c, lw=1.8 if c == TARGET else 1)
    ax.axvspan(RAMADAN_START, RAMADAN_END, alpha=0.15, label="Ramadan")
    ax.set(title="Daily mean consumption (units undocumented)", ylabel="consumption")
    ax.legend(ncol=5)
    savefig(fig, "eda_01_year_daily_mean.png")

    by_dow = y.groupby(df.index.dayofweek).mean().round(0)
    by_dow.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    print("\nMean total demand by day of week:\n" + by_dow.to_string())
    print(f"Peak hour of the average daily profile: {y.groupby(hour).mean().idxmax():.2f}")
    prof = y.groupby([df.index.month, hour]).mean().unstack(0)
    fig, ax = plt.subplots(figsize=(10, 4))
    cmap = plt.get_cmap("viridis", 12)
    for m in prof.columns:
        ax.plot(prof.index, prof[m], color=cmap(m - 1), label=pd.Timestamp(2017, m, 1).strftime("%b"))
    ax.set(title="Average daily profile of total demand by month", xlabel="hour of day", ylabel="total")
    ax.legend(ncol=6, fontsize=8)
    savefig(fig, "eda_02_daily_profile_by_month.png")

    # wind speed: two-level anomaly -> excluded
    high = df["wind_speed"] > 1.0
    switches = int((high != high.shift()).sum() - 1)
    q = df["wind_speed"].quantile([0.25, 0.5, 0.75]).round(3).to_dict()
    print(f"\nWind speed quartiles {q}; switches between low (<1) and high (>1) level: {switches}"
          " -> excluded as physically implausible")
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    axes[0].plot(df.index, df["wind_speed"], lw=0.3)
    axes[0].set(title="Wind speed over time", ylabel="wind_speed")
    axes[1].hist(df["wind_speed"], bins=200)
    axes[1].set(title="Wind speed histogram", yscale="log")
    savefig(fig, "eda_03_wind_speed.png")

    g, d = df["general_diffuse_flows"], df["diffuse_flows"]
    night = (df.index.hour < 5) | (df.index.hour >= 22)
    print(f"Solar columns: diffuse > general in {(d > g).mean():.1%} of rows; night maxima "
          f"general={g[night].max():.3f}, diffuse={d[night].max():.3f}")

    dly = df[["temperature", TARGET]].resample("D").mean()
    print(f"Correlation of daily mean temperature with daily mean demand: "
          f"{dly['temperature'].corr(dly[TARGET]):.3f}")

    for name, lag in [("1 hour", 6), ("6 hours", 36), ("1 day", 144), ("7 days", 1008)]:
        print(f"   autocorrelation at lag {name:<8}: {y.autocorr(lag):.4f}")
    lags = np.arange(0, 1008 + 1, 3)
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(lags / 144, [y.autocorr(int(l)) for l in lags])
    ax.set(title="Autocorrelation of total demand", xlabel="lag (days)", ylabel="ACF")
    savefig(fig, "eda_04_autocorrelation.png")

    before = (df.index >= RAMADAN_START - pd.Timedelta(days=21)) & (df.index < RAMADAN_START)
    during = (df.index >= RAMADAN_START) & (df.index < RAMADAN_END)
    print("\nRamadan 2017:")
    fig, ax = plt.subplots(figsize=(10, 4))
    for mask, lab in [(before, "3 weeks before"), (during, "Ramadan")]:
        p = y[mask].groupby(hour[mask]).mean()
        ax.plot(p.index, p, label=lab)
        print(f"   {lab:<15} mean={y[mask].mean():>9.0f}  peak hour={p.idxmax():5.2f}  "
              f"night (00-04h) mean={y[mask & (df.index.hour < 4)].mean():>9.0f}")
    ax.set(title="Average daily profile before and during Ramadan 2017", xlabel="hour of day", ylabel="total")
    ax.legend()
    savefig(fig, "eda_05_ramadan.png")


# =============================================================================
# 4. LEAK-FREE PREPROCESSING
# =============================================================================
def add_calendar(df):
    out = df.copy()
    minute = out.index.hour * 60 + out.index.minute
    out["hour_sin"], out["hour_cos"] = np.sin(2 * np.pi * minute / 1440), np.cos(2 * np.pi * minute / 1440)
    dow = out.index.dayofweek
    out["dow_sin"], out["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    out["is_ramadan"] = ((out.index >= RAMADAN_START) & (out.index < RAMADAN_END)).astype(float)
    return out


def split_boundaries(index):
    days = index.normalize().unique()
    n_train, n_val = round(len(days) * TRAIN_FRAC), round(len(days) * VAL_FRAC)
    train_end, val_end = days[n_train], days[n_train + n_val]
    end = index[-1] + pd.Timedelta("10min")
    return {"train": (index[0], train_end), "val": (train_end, val_end), "test": (val_end, end)}


class StandardScaler:
    """z = (x - mean) / std with statistics from TRAINING rows only."""

    def fit(self, df, cols):
        self.mean, self.std = df[cols].mean(), df[cols].std()
        return self

    def transform(self, df):
        out = df.copy()
        cols = self.mean.index
        out[cols] = (out[cols] - self.mean) / self.std
        return out

    def inverse_target(self, z):
        return z * self.std[TARGET] + self.mean[TARGET]


def make_origins(index, start, end, stride):
    """Origins whose whole 144-step target lies in [start, end), with 7 days of history available."""
    pos_start, pos_end = index.searchsorted(start), index.searchsorted(end)
    first = max(pos_start, MAX_CONTEXT)
    return np.arange(first, pos_end - HORIZON + 1, stride)


def gather(values, origins, offset, length):
    return values[origins[:, None] + offset + np.arange(length)]


def preprocess(df):
    header("4. PREPROCESSING (chronological split, scaling on training rows only)")
    raw = add_calendar(df)
    bounds = split_boundaries(raw.index)
    train_rows = raw.loc[bounds["train"][0]: bounds["train"][1] - pd.Timedelta("10min")]
    scaler = StandardScaler().fit(train_rows, [TARGET] + WEATHER_FEATURES)
    scaled = scaler.transform(raw)
    origins = {"train": make_origins(raw.index, *bounds["train"], TRAIN["train_stride"]),
               "val": make_origins(raw.index, *bounds["val"], EVAL_STRIDE),
               "test": make_origins(raw.index, *bounds["test"], EVAL_STRIDE)}
    for k, (a, b) in bounds.items():
        print(f"   {k:<5}: {a.date()} -> {(b - pd.Timedelta('10min')).date()}  "
              f"({int((b - a) / pd.Timedelta('1D'))} days, {len(origins[k]):,} forecast origins)")
    print("   scaler mean:", scaler.mean.round(3).to_dict())
    print("   scaler std :", scaler.std.round(3).to_dict())
    return {"index": raw.index, "y_raw": raw[TARGET].to_numpy(np.float32),
            "y": scaled[TARGET].to_numpy(np.float32),
            "weather": scaled[WEATHER_FEATURES].to_numpy(np.float32),
            "calendar": scaled[CALENDAR_FEATURES].to_numpy(np.float32),
            "scaler": scaler, "bounds": bounds, "origins": origins}


class WindowLoader:
    """
    Batches of forecast windows gathered by fancy indexing (fast).
    x_past (B, L, F): [scaled demand, calendar(5), past weather(4) if enabled]
    x_future_cal (B, 144, 5): calendar of the target steps (known in advance)
    Future weather is NEVER provided.
    """

    def __init__(self, data, split, context, use_weather, batch_size, shuffle, device, seed):
        parts = [data["y"][:, None], data["calendar"]] + ([data["weather"]] if use_weather else [])
        self.past = torch.tensor(np.concatenate(parts, axis=1))
        self.cal = torch.tensor(data["calendar"])
        self.y = torch.tensor(data["y"])
        self.origins = data["origins"][split]
        self.batch_size, self.shuffle, self.device = batch_size, shuffle, device
        self.rng = np.random.default_rng(seed)
        self.past_offsets, self.future_offsets = torch.arange(-context, 0), torch.arange(HORIZON)

    @property
    def n_features(self):
        return self.past.shape[1]

    @property
    def n_calendar(self):
        return self.cal.shape[1]

    def __len__(self):
        return math.ceil(len(self.origins) / self.batch_size)

    def __iter__(self):
        order = self.rng.permutation(len(self.origins)) if self.shuffle else np.arange(len(self.origins))
        for b in range(len(self)):
            o = torch.from_numpy(self.origins[order[b * self.batch_size:(b + 1) * self.batch_size]])
            p_idx, f_idx = o[:, None] + self.past_offsets, o[:, None] + self.future_offsets
            yield (self.past[p_idx].to(self.device), self.cal[f_idx].to(self.device),
                   self.y[f_idx].to(self.device))


# =============================================================================
# 5. METRICS AND SEASONAL-NAIVE BASELINE
# =============================================================================
def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def smape(y, p):
    return float(100 * np.mean(2 * np.abs(y - p) / (np.abs(y) + np.abs(p))))


def horizon_table(y_true, y_pred, run, split):
    return pd.DataFrame([{"run": run, "split": split, "horizon": h, "MAE": mae(y_true[:, :n], y_pred[:, :n]),
                          "RMSE": rmse(y_true[:, :n], y_pred[:, :n]), "sMAPE": smape(y_true[:, :n], y_pred[:, :n])}
                         for h, n in HORIZONS.items()])


def seasonal_naive(y, origins, period, horizon=HORIZON):
    k = np.arange(horizon)
    return y[origins[:, None] - period + (k % period)]


def run_baselines(data):
    header("5. SEASONAL-NAIVE BASELINES (period chosen on validation)")
    y = data["y_raw"]
    rows = []
    for name, period in [("naive_daily", STEPS_PER_DAY), ("naive_weekly", 7 * STEPS_PER_DAY)]:
        for split in ["val", "test"]:
            o = data["origins"][split]
            rows.append(horizon_table(gather(y, o, 0, HORIZON), seasonal_naive(y, o, period), name, split))
    res = pd.concat(rows, ignore_index=True)
    print(res.round({"MAE": 1, "RMSE": 1, "sMAPE": 3}).to_string(index=False))
    val24 = res[(res.split == "val") & (res.horizon == "24h")].set_index("run")["MAE"]
    print(f"Selected on validation (24h MAE): {val24.idxmin()}")
    res.to_csv(TABLES / "baseline_metrics.csv", index=False)
    return res, val24.idxmin()


# =============================================================================
# 6. MODELS
# =============================================================================
class ScratchLSTMLayer(nn.Module):
    """
    LSTM layer written with basic tensor operations (no nn.LSTM / nn.LSTMCell).
        i = sig(x W_xi + h W_hi + b_i)   f = sig(x W_xf + h W_hf + b_f)   o = sig(x W_xo + h W_ho + b_o)
        g = tanh(x W_xg + h W_hg + b_g)  c_t = f * c_{t-1} + i * g        h_t = o * tanh(c_t)
    The four gates share one matrix (order i, f, g, o, as in PyTorch); the input projection is
    computed for all steps before the loop; forget-gate bias initialised to 1.
    """

    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.W_x = nn.Parameter(torch.empty(input_size, 4 * hidden_size))
        self.W_h = nn.Parameter(torch.empty(hidden_size, 4 * hidden_size))
        self.b = nn.Parameter(torch.zeros(4 * hidden_size))
        k = 1.0 / math.sqrt(hidden_size)
        nn.init.uniform_(self.W_x, -k, k)
        nn.init.uniform_(self.W_h, -k, k)
        with torch.no_grad():
            self.b.zero_()
            self.b[hidden_size: 2 * hidden_size] = 1.0

    def forward(self, x, state=None, return_sequence=True):
        B, T, _ = x.shape
        H = self.hidden_size
        h, c = (x.new_zeros(B, H), x.new_zeros(B, H)) if state is None else state
        x_proj = x @ self.W_x + self.b
        outputs = []
        for t in range(T):
            i, f, g, o = (x_proj[:, t] + h @ self.W_h).chunk(4, dim=1)
            i, f, o, g = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o), torch.tanh(g)
            c = f * c + i * g
            h = o * torch.tanh(c)
            if return_sequence:
                outputs.append(h)
        return (torch.stack(outputs, dim=1) if return_sequence else None), (h, c)


class LSTMForecaster(nn.Module):
    """Past window read as hourly tokens (6 steps x F features, nothing averaged) -> scratch LSTM ->
    final hidden state -> MLP -> 144 forecasts (direct multi-output)."""

    def __init__(self, n_features, hidden=128, layers=1, dropout=0.1, horizon=HORIZON, patch=6):
        super().__init__()
        self.patch = patch
        self.layers = nn.ModuleList([ScratchLSTMLayer(n_features * patch if i == 0 else hidden, hidden)
                                     for i in range(layers)])
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, horizon))

    def forward(self, x_past, x_future_cal=None):
        B, L, F_ = x_past.shape
        h_in = x_past.reshape(B, L // self.patch, self.patch * F_)
        for i, layer in enumerate(self.layers):
            last = i == len(self.layers) - 1
            seq, (h_T, _) = layer(h_in, return_sequence=not last)
            if not last:
                h_in = self.dropout(seq)
        return self.head(self.dropout(h_T))


class PatchTST(nn.Module):
    """PatchTST (Nie et al., 2023): patches of 12 steps, stride 6, Transformer encoder, flatten head.
    Channel-independent, so it uses the demand channel only."""

    def __init__(self, context, horizon=HORIZON, patch_len=12, stride=6, d_model=128, n_heads=16,
                 n_layers=3, d_ff=256, dropout=0.2):
        super().__init__()
        self.patch_len, self.stride = patch_len, stride
        self.n_patches = (context - patch_len) // stride + 2
        self.embed = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.empty(1, self.n_patches, d_model).uniform_(-0.02, 0.02))
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Linear(self.n_patches * d_model, horizon)

    def forward(self, x_past, x_future_cal=None):
        x = x_past[..., 0]
        x = torch.cat([x, x[:, -1:].expand(-1, self.stride)], dim=1)
        z = self.drop(self.embed(x.unfold(1, self.patch_len, self.stride)) + self.pos)
        return self.head(self.encoder(z).flatten(1))


class GLU(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin = nn.Linear(d_in, 2 * d_out)

    def forward(self, x):
        a, b = self.lin(x).chunk(2, dim=-1)
        return torch.sigmoid(a) * b


class GateAddNorm(nn.Module):
    def __init__(self, d, dropout):
        super().__init__()
        self.drop, self.glu, self.norm = nn.Dropout(dropout), GLU(d, d), nn.LayerNorm(d)

    def forward(self, x, skip):
        return self.norm(skip + self.glu(self.drop(x)))


class GRN(nn.Module):
    """Gated residual network: LayerNorm(skip(a) + GLU(W1 ELU(W2 a)))."""

    def __init__(self, d_in, d_hidden, d_out, dropout):
        super().__init__()
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.fc1, self.fc2 = nn.Linear(d_in, d_hidden), nn.Linear(d_hidden, d_out)
        self.drop, self.glu, self.norm = nn.Dropout(dropout), GLU(d_out, d_out), nn.LayerNorm(d_out)

    def forward(self, a):
        return self.norm(self.skip(a) + self.glu(self.drop(self.fc2(F.elu(self.fc1(a))))))


class VariableSelection(nn.Module):
    def __init__(self, n_vars, patch, d, dropout):
        super().__init__()
        self.embed_w = nn.Parameter(torch.randn(n_vars, patch, d) * patch ** -0.5)
        self.embed_b = nn.Parameter(torch.zeros(n_vars, d))
        self.selector = GRN(n_vars * d, d, n_vars, dropout)
        self.var_grns = nn.ModuleList([GRN(d, d, d, dropout) for _ in range(n_vars)])

    def forward(self, x):                                       # (B, T, V, patch)
        e = torch.einsum("btvp,vpd->btvd", x, self.embed_w) + self.embed_b
        w = torch.softmax(self.selector(e.flatten(2)), dim=-1)
        h = torch.stack([g(e[:, :, i]) for i, g in enumerate(self.var_grns)], dim=2)
        return (w.unsqueeze(-1) * h).sum(dim=2), w


class InterpretableAttention(nn.Module):
    def __init__(self, d, n_heads, dropout):
        super().__init__()
        self.h, self.dk = n_heads, d // n_heads
        self.q, self.k = nn.Linear(d, d), nn.Linear(d, d)
        self.v, self.out = nn.Linear(d, self.dk), nn.Linear(self.dk, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, query, keys, mask):
        B, Tf, _ = query.shape
        T = keys.shape[1]
        q = self.q(query).view(B, Tf, self.h, self.dk).transpose(1, 2)
        k = self.k(keys).view(B, T, self.h, self.dk).transpose(1, 2)
        scores = (q @ k.transpose(-1, -2) / self.dk ** 0.5).masked_fill(~mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1).mean(dim=1)       # heads averaged (shared values)
        return self.out(self.drop(attn) @ self.v(keys)), attn


class TFT(nn.Module):
    """Compact Temporal Fusion Transformer (Lim et al., 2021): variable selection (past / known future),
    GRNs, LSTM encoder-decoder, gated skips, interpretable causal attention. No static covariates,
    point forecasts trained with MSE, hourly tokens."""

    def __init__(self, n_past, n_future, context, horizon=HORIZON, patch=6, d=64, n_heads=4, dropout=0.1):
        super().__init__()
        self.patch, self.Tp, self.Tf = patch, context // patch, horizon // patch
        self.vsn_past = VariableSelection(n_past, patch, d, dropout)
        self.vsn_future = VariableSelection(n_future, patch, d, dropout)
        self.encoder, self.decoder = nn.LSTM(d, d, batch_first=True), nn.LSTM(d, d, batch_first=True)
        self.lstm_gate = GateAddNorm(d, dropout)
        self.enrich = GRN(d, d, d, dropout)
        self.attention = InterpretableAttention(d, n_heads, dropout)
        self.attn_gate = GateAddNorm(d, dropout)
        self.pos_grn = GRN(d, d, d, dropout)
        self.out_gate = GateAddNorm(d, dropout)
        self.head = nn.Linear(d, patch)
        T = self.Tp + self.Tf
        self.register_buffer("mask", torch.arange(T)[None, :] <= torch.arange(self.Tp, T)[:, None],
                             persistent=False)

    def _tokens(self, x):
        B, L, V = x.shape
        return x.reshape(B, L // self.patch, self.patch, V).transpose(2, 3)

    def forward(self, x_past, x_future_cal):
        xp, wp = self.vsn_past(self._tokens(x_past))
        xf, wf = self.vsn_future(self._tokens(x_future_cal))
        enc, state = self.encoder(xp)
        dec, _ = self.decoder(xf, state)
        lstm_out = self.lstm_gate(torch.cat([enc, dec], 1), torch.cat([xp, xf], 1))
        enriched = self.enrich(lstm_out)
        query = enriched[:, self.Tp:]
        att, attn = self.attention(query, enriched, self.mask)
        x = self.out_gate(self.pos_grn(self.attn_gate(att, query)), lstm_out[:, self.Tp:])
        self.past_var_weights, self.future_var_weights, self.attn_weights = wp.detach(), wf.detach(), attn.detach()
        return self.head(x).flatten(1)


class RevIN(nn.Module):
    """Reversible instance normalisation (Kim et al., 2022) on the demand channel, statistics from the
    input window only (no leakage)."""

    def __init__(self, model, eps=1e-5):
        super().__init__()
        self.model, self.eps = model, eps

    def forward(self, x_past, x_future_cal=None):
        y = x_past[..., :1]
        mu, sd = y.mean(dim=1, keepdim=True), y.std(dim=1, keepdim=True) + self.eps
        out = self.model(torch.cat([(y - mu) / sd, x_past[..., 1:]], dim=-1), x_future_cal)
        return out * sd[:, :, 0] + mu[:, :, 0]


def build_model(model, n_features, n_calendar, context, revin=True):
    if model == "lstm":
        m = LSTMForecaster(n_features)
    elif model == "patchtst":
        m = PatchTST(context)
    elif model == "tft":
        m = TFT(n_features, n_calendar, context)
    else:
        raise ValueError(model)
    return RevIN(m) if revin else m


# =============================================================================
# 7. LSTM FROM SCRATCH: CORRECTNESS TEST AND SPEED BENCHMARK
# =============================================================================
def lstm_checks(device):
    header("6. LSTM FROM SCRATCH: EQUIVALENCE WITH torch.nn.LSTM AND SPEED")
    torch.manual_seed(0)
    ours, ref = ScratchLSTMLayer(10, 32), nn.LSTM(10, 32, batch_first=True)
    with torch.no_grad():
        ref.weight_ih_l0.copy_(ours.W_x.T)
        ref.weight_hh_l0.copy_(ours.W_h.T)
        ref.bias_ih_l0.copy_(ours.b)
        ref.bias_hh_l0.zero_()
    x1 = torch.randn(8, 60, 10, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    out1, (_, c1) = ours(x1)
    out2, (_, c2) = ref(x2)
    (out1 ** 2).sum().backward()
    (out2 ** 2).sum().backward()
    diffs = {"output": (out1 - out2).abs().max().item(), "final cell": (c1 - c2[0]).abs().max().item(),
             "input gradient": (x1.grad - x2.grad).abs().max().item(),
             "W_h gradient": (ours.W_h.grad - ref.weight_hh_l0.grad.T).abs().max().item()}
    for k, v in diffs.items():
        print(f"   max |{k} difference| = {v:.2e}")
    ok = all(v < 1e-4 for v in diffs.values())
    print("   PASSED: scratch LSTM matches nn.LSTM" if ok else "   FAILED: scratch LSTM differs from nn.LSTM")

    rows = []
    devices = ["cpu"] + ([device.type] if device.type != "cpu" else [])
    lengths = (144,) if SMOKE else (144, 1008)
    for dev_name in devices:
        dev = torch.device(dev_name)
        for T in lengths:
            x = torch.randn(256, T, 10, device=dev)
            for name, layer in [("scratch", ScratchLSTMLayer(10, 128)), ("nn.LSTM", nn.LSTM(10, 128, batch_first=True))]:
                layer = layer.to(dev)
                times = []
                for _ in range(3):                       # first repetition = warm-up
                    t0 = time.time()
                    layer(x)[0][:, -1].sum().backward()
                    sync(dev)
                    times.append(time.time() - t0)
                rows.append({"device": dev_name, "steps": T, "layer": name, "sec_per_batch": np.mean(times[1:])})
    bench = pd.DataFrame(rows).pivot_table(index=["steps", "device"], columns="layer", values="sec_per_batch")
    bench["ratio"] = bench["scratch"] / bench["nn.LSTM"]
    print("\nForward+backward time per batch (batch 256, hidden 128):\n" + bench.round(3).to_string())
    bench.to_csv(TABLES / "lstm_benchmark.csv")
    pd.Series(diffs).to_csv(TABLES / "lstm_equivalence_test.csv", header=["max_abs_difference"])


# =============================================================================
# 8. TRAINING AND EVALUATION (shared by every deep model)
# =============================================================================
@torch.no_grad()
def predict(model, loader, scaler):
    model.eval()
    out = [model(xp, xf).float().cpu().numpy() for xp, xf, _ in loader]
    return scaler.inverse_target(np.concatenate(out))


def run_name(model, ctx, weather, seed, revin=True, lr=None):
    name = f"{model}_ctx{ctx}_{'wx' if weather else 'nowx'}_s{seed}"
    if not revin:
        name += "_norevin"
    if lr is not None:
        name += f"_lr{lr:g}"
    return name


def train_run(data, device, model_name, ctx, weather, seed, lr, revin=True, name=None):
    """Train one configuration (or reuse it if it already finished) and return its summary."""
    name = name or run_name(model_name, ctx, weather, seed, revin)
    d = RUNS / name
    if (d / "meta.json").exists():
        print(f"   [skip] {name}: already finished (delete outputs/runs/{name} to retrain)")
        return json.loads((d / "meta.json").read_text())

    # On CPU, the OS kills the process before PyTorch can report out-of-memory, so the largest model
    # (PatchTST, 7-day history: about 6 GB at batch 256) starts with 2 accumulated half-batches there.
    accum = 2 if (device.type == "cpu" and model_name == "patchtst" and ctx == "7d") else 1
    while True:                                  # retry with gradient accumulation if memory runs out
        try:
            return _train(data, device, model_name, ctx, weather, seed, lr, revin, name, accum)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower() or accum >= 8:
                raise
            accum *= 2
            print(f"   out of memory -> retrying {name} with gradient accumulation x{accum} "
                  f"(same effective batch of {TRAIN['batch']})")
            if device.type == "cuda":
                torch.cuda.empty_cache()
            elif device.type == "mps":
                torch.mps.empty_cache()


def _train(data, device, model_name, ctx, weather, seed, lr, revin, name, accum):
    set_seed(seed)
    L = CONTEXTS[ctx]
    micro = TRAIN["batch"] // accum
    mk = lambda split, shuffle, bs: WindowLoader(data, split, L, weather, bs, shuffle, device, seed)
    train_loader = mk("train", True, micro)
    val_loader, test_loader = mk("val", False, micro), mk("test", False, micro)
    model = build_model(model_name, train_loader.n_features, train_loader.n_calendar, L, revin).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n>>> {name} | device {device} | lr {lr:g} | inputs/step {train_loader.n_features} | "
          f"params {n_params:,} | train windows {len(train_loader.origins):,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=TRAIN["wd"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
    loss_fn = nn.MSELoss()
    y_val = gather(data["y_raw"], data["origins"]["val"], 0, HORIZON)
    y_test = gather(data["y_raw"], data["origins"]["test"], 0, HORIZON)
    ckpt = CKPT / f"{name}.pt"
    best, bad, history, t_start = float("inf"), 0, [], time.time()

    for epoch in range(1, TRAIN["epochs"] + 1):
        model.train()
        t0, total, n, steps = time.time(), 0.0, 0, 0
        opt.zero_grad(set_to_none=True)
        for bi, (xp, xf, y) in enumerate(train_loader):
            if SMOKE and bi >= 2 * accum:
                break
            loss = loss_fn(model(xp, xf), y)
            (loss / accum if accum > 1 else loss).backward()  # accumulated gradient = full-batch mean
            total += loss.item() * len(y)
            n += len(y)
            if (bi + 1) % accum == 0 or bi == len(train_loader) - 1:
                nn.utils.clip_grad_norm_(model.parameters(), TRAIN["clip"])
                opt.step()
                opt.zero_grad(set_to_none=True)
                steps += 1
        train_time = time.time() - t0
        val_mae = mae(y_val, predict(model, val_loader, data["scaler"]))
        sched.step(val_mae)
        history.append({"epoch": epoch, "train_mse_scaled": total / n, "val_mae": val_mae,
                        "lr": opt.param_groups[0]["lr"], "epoch_train_sec": train_time})
        improved = val_mae < best
        if improved:
            best, bad = val_mae, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
        print(f"    epoch {epoch:3d} | train MSE(scaled) {total / n:.4f} | val MAE {val_mae:9.1f} | "
              f"lr {opt.param_groups[0]['lr']:.1e} | {train_time:6.1f}s{'  *best*' if improved else ''}", flush=True)
        if bad >= TRAIN["patience"]:
            print(f"    early stopping (no validation improvement for {TRAIN['patience']} epochs)")
            break

    total_time = time.time() - t_start
    model.load_state_dict(torch.load(ckpt, map_location=device))
    t_inf = time.time()
    test_pred = predict(model, test_loader, data["scaler"])
    sync(device)
    inference = time.time() - t_inf
    val_pred = predict(model, val_loader, data["scaler"])

    res = pd.concat([horizon_table(y_val, val_pred, name, "val"), horizon_table(y_test, test_pred, name, "test")],
                    ignore_index=True)
    d = RUNS / name
    d.mkdir(parents=True, exist_ok=True)
    res.to_csv(d / "metrics.csv", index=False)
    pd.DataFrame(history).to_csv(d / "history.csv", index=False)
    np.save(d / "test_pred.npy", test_pred)
    meta = {"run": name, "model": model_name, "ctx": ctx, "weather": bool(weather), "seed": seed, "lr": lr,
            "revin": revin, "device": str(device), "n_params": n_params, "best_val_mae": best,
            "epochs_run": len(history), "train_total_sec": round(total_time, 1),
            "test_inference_sec": round(inference, 2)}
    (d / "meta.json").write_text(json.dumps(meta, indent=2))        # written last: marks the run as finished
    t = res[res.split == "test"].set_index("horizon")["MAE"]
    print(f"    done in {total_time / 60:.1f} min | best val MAE {best:.1f} | "
          f"test MAE 1h {t['1h']:.0f}, 6h {t['6h']:.0f}, 24h {t['24h']:.0f}", flush=True)
    return meta


def run_experiments(data, device):
    header("7. TRAINING ALL MODELS")
    # 7a. TFT learning rate, selected on VALIDATION only (24 h history, no weather, seed 42)
    print("7a. TFT learning-rate selection on validation (24 h history, no weather, seed 42)")
    lr_val = {}
    for lr in TFT_LR_CANDIDATES:
        m = train_run(data, device, "tft", "24h", False, 42, lr, name=run_name("tft", "24h", False, 42, lr=lr))
        lr_val[lr] = m["best_val_mae"]
    LR["tft"] = min(lr_val, key=lr_val.get)
    print(f"    validation MAE by learning rate: { {f'{k:g}': round(v, 1) for k, v in lr_val.items()} } "
          f"-> TFT uses {LR['tft']:g}")
    pd.Series(lr_val, name="best_val_mae").to_csv(TABLES / "tft_lr_selection.csv")

    # 7b. full grid: 10 configurations x 3 seeds (PatchTST is channel-independent: no weather)
    configs = [("lstm", c, w) for c in CONTEXTS for w in (False, True)] + \
              [("patchtst", c, False) for c in CONTEXTS] + \
              [("tft", c, w) for c in CONTEXTS for w in (False, True)]
    jobs = [(m, c, w, s) for s in SEEDS for (m, c, w) in configs]
    print(f"\n7b. Main grid: {len(configs)} configurations x {len(SEEDS)} seeds = {len(jobs)} runs")
    for k, (m, c, w, s) in enumerate(jobs, 1):
        print(f"\n[{k}/{len(jobs)}]", end="")
        train_run(data, device, m, c, w, s, LR[m])

    # 7c. RevIN ablation (LSTM, 24 h history, seed 42)
    print("\n7c. RevIN ablation (LSTM, 24 h history, seed 42)")
    for w in (False, True):
        train_run(data, device, "lstm", "24h", w, 42, LR["lstm"], revin=False)


# =============================================================================
# 9. FINAL ANALYSIS: TABLES, ERROR ANALYSIS, COST, INTERPRETABILITY, FIGURES
# =============================================================================
NAME = re.compile(r"^(?P<model>lstm|patchtst|tft)_ctx(?P<ctx>24h|7d)_(?P<wx>wx|nowx)_s(?P<seed>\d+)(?P<norevin>_norevin)?$")
LABEL = {"lstm": "LSTM (scratch)", "patchtst": "PatchTST", "tft": "TFT", "naive_weekly": "Seasonal naive (weekly)"}


def collect_runs():
    rows = [pd.read_csv(p / "metrics.csv") for p in sorted(RUNS.iterdir()) if NAME.match(p.name)
            and (p / "meta.json").exists()]
    d = pd.concat(rows, ignore_index=True)
    d = pd.concat([d, d["run"].str.extract(NAME)], axis=1)
    d["revin"] = d["norevin"].isna()
    d["config"] = d["model"] + "_ctx" + d["ctx"] + "_" + d["wx"] + np.where(d["revin"], "", "_norevin")
    d.drop(columns=["norevin"]).to_csv(TABLES / "all_runs.csv", index=False)
    return d


def summary_table(d, base):
    g = d.groupby(["config", "model", "ctx", "wx", "revin", "split", "horizon"])
    t = g[["MAE", "RMSE", "sMAPE"]].agg(["mean", "std"]).reset_index()
    t.columns = ["_".join(c).strip("_") for c in t.columns]
    t["n_seeds"] = g.size().values
    b = base.rename(columns={"run": "config", "MAE": "MAE_mean", "RMSE": "RMSE_mean", "sMAPE": "sMAPE_mean"})
    b["model"], b["n_seeds"] = b["config"], 1
    return pd.concat([t, b], ignore_index=True)


def fmt(m, s):
    return f"{m:,.0f}" if pd.isna(s) else f"{m:,.0f} ± {s:,.0f}"


def run_dirs(config):
    return sorted(p for p in RUNS.glob(f"{config}_s*") if NAME.match(p.name)
                  and ("_norevin" in p.name) == config.endswith("_norevin"))


def analyze(data, base, device):
    header("8. FINAL RESULTS")
    d = collect_runs()
    t = summary_table(d, base)
    t.to_csv(TABLES / "summary_all.csv", index=False)

    print("8.1 Test MAE (mean ± std over seeds)")
    test = t[t.split == "test"].copy()
    test["MAE"] = [fmt(m, s) for m, s in zip(test.MAE_mean, test.MAE_std)]
    pv = test.pivot_table(index=["config", "n_seeds"], columns="horizon", values="MAE", aggfunc="first")[["1h", "6h", "24h"]]
    print(pv.to_string())
    pv.to_csv(TABLES / "test_mae_table.csv")
    sm = test.pivot_table(index="config", columns="horizon", values="sMAPE_mean")[["1h", "6h", "24h"]].round(2)
    print("\nTest sMAPE (%):\n" + sm.to_string())
    sm.to_csv(TABLES / "test_smape_table.csv")
    vt = t[t.split == "val"].copy()
    vt["MAE"] = [fmt(m, s) for m, s in zip(vt.MAE_mean, vt.MAE_std)]
    print("\nValidation MAE (mean ± std over seeds):\n" +
          vt.pivot_table(index="config", columns="horizon", values="MAE", aggfunc="first")[["1h", "6h", "24h"]].to_string())

    v = t[(t.split == "val") & (t.horizon == "24h") & t.model.isin(["lstm", "patchtst", "tft"]) & (t.revin == True)]
    best = {m: g.loc[g.MAE_mean.idxmin(), "config"] for m, g in v.groupby("model")}
    print("\nBest configuration per model (chosen on VALIDATION 24h MAE):", best)
    (TABLES / "best_configs.json").write_text(json.dumps(best, indent=2))

    idx, y = data["index"], data["y_raw"]
    o_test = data["origins"]["test"]
    y_test = gather(y, o_test, 0, HORIZON)
    preds = {m: np.mean([np.load(p / "test_pred.npy") for p in run_dirs(c)], axis=0) for m, c in best.items()}
    preds["naive_weekly"] = seasonal_naive(y, o_test, 7 * STEPS_PER_DAY)

    # Figure 1: error vs lead time
    fig, ax = plt.subplots(figsize=(10, 4))
    for m, p in preds.items():
        ax.plot(np.arange(1, HORIZON + 1) / 6, np.abs(y_test - p).mean(0), label=LABEL[m])
    ax.set(title="Test MAE by forecast lead time", xlabel="lead time (hours)", ylabel="MAE")
    ax.legend()
    savefig(fig, "fig1_mae_by_lead_time.png")

    # Figure 2: history length x weather
    print("\n8.2 History length and weather (test MAE at 24 h)")
    e = t[(t.split == "test") & (t.horizon == "24h") & t.model.isin(["lstm", "patchtst", "tft"]) & (t.revin == True)]
    print(e[["config", "MAE_mean", "MAE_std", "n_seeds"]].round(0).to_string(index=False))
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, (ctx, wx) in enumerate([("24h", "nowx"), ("7d", "nowx"), ("24h", "wx"), ("7d", "wx")]):
        vals = [e[(e.model == m) & (e.ctx == ctx) & (e.wx == wx)] for m in ["lstm", "patchtst", "tft"]]
        mu = [x.MAE_mean.iloc[0] if len(x) else np.nan for x in vals]
        sd = [x.MAE_std.iloc[0] if len(x) else np.nan for x in vals]
        ax.bar(np.arange(3) + (i - 1.5) * 0.2, mu, 0.2, yerr=np.nan_to_num(sd), capsize=3,
               label=f"context {ctx}, {'with' if wx == 'wx' else 'no'} weather")
    bl = t[(t.config == "naive_weekly") & (t.split == "test") & (t.horizon == "24h")].MAE_mean.iloc[0]
    ax.axhline(bl, color="k", ls="--", lw=1, label="seasonal naive (weekly)")
    ax.set_xticks(range(3), [LABEL[m] for m in ["lstm", "patchtst", "tft"]])
    ax.set(title="Test 24h MAE by context length and weather (error bars: std over seeds)", ylabel="MAE")
    ax.legend(fontsize=8)
    savefig(fig, "fig2_context_weather.png")

    # Error analysis
    print("\n8.3 Error analysis on test (24 h horizon, seed-averaged forecasts of the best configurations)")
    tgt = idx[(o_test[:, None] + np.arange(HORIZON)).ravel()]
    hours = np.asarray(tgt.hour).reshape(y_test.shape)
    weekend = (np.asarray(tgt.dayofweek) >= 5).reshape(y_test.shape)
    hi, lo = np.quantile(y_test, 0.9), np.quantile(y_test, 0.1)
    rows = []
    for m, p in preds.items():
        err = np.abs(y_test - p)
        rows.append({"model": LABEL[m], "all": err.mean(), "peak (top 10% demand)": err[y_test >= hi].mean(),
                     "low (bottom 10%)": err[y_test <= lo].mean(), "weekday": err[~weekend].mean(),
                     "weekend": err[weekend].mean(), "bias (pred - actual)": (p - y_test).mean()})
    ea = pd.DataFrame(rows).set_index("model").round(0)
    print(ea.to_string())
    ea.to_csv(TABLES / "error_analysis.csv")
    fig, ax = plt.subplots(figsize=(10, 4))
    for m, p in preds.items():
        err = np.abs(y_test - p)
        ax.plot(range(24), [err[hours == h].mean() for h in range(24)], marker="o", ms=3, label=LABEL[m])
    ax.set(title="Test MAE by hour of day of the forecast target", xlabel="hour of day", ylabel="MAE")
    ax.legend()
    savefig(fig, "fig4_mae_by_hour.png")
    fig, axes = plt.subplots(2, 1, figsize=(11, 7))
    for ax, day in zip(axes, ["2017-11-20", "2017-12-17"]):
        pos = np.where(idx[o_test] == pd.Timestamp(day))[0]
        if not len(pos):
            continue
        k = pos[0]
        tt = idx[o_test[k]: o_test[k] + HORIZON]
        ax.plot(tt, y_test[k], "k", lw=2, label="actual")
        for m, p in preds.items():
            ax.plot(tt, p[k], lw=1.2, label=LABEL[m])
        ax.set(title=f"24-hour forecast issued {day} 00:00 ({pd.Timestamp(day).day_name()})", ylabel="total")
    axes[0].legend(fontsize=8, ncol=5)
    savefig(fig, "fig5_forecast_vs_actual.png")

    # Compute cost
    print("\n8.4 Computational cost (seed 42 runs)")
    cost = []
    for p in sorted(RUNS.glob("*_s42")):
        if NAME.match(p.name) and (p / "meta.json").exists():
            m = json.loads((p / "meta.json").read_text())
            cost.append({"run": p.name, "device": m["device"], "params": m["n_params"], "epochs": m["epochs_run"],
                         "train_min": round(m["train_total_sec"] / 60, 1),
                         "sec_per_epoch": round(m["train_total_sec"] / m["epochs_run"], 1),
                         "test_inference_sec": m["test_inference_sec"]})
    cost = pd.DataFrame(cost)
    print(cost.to_string(index=False))
    cost.to_csv(TABLES / "compute_cost.csv", index=False)

    # TFT interpretability
    print("\n8.5 TFT interpretability (variable selection and attention, test set)")
    past_names = ["demand"] + CALENDAR_FEATURES + WEATHER_FEATURES
    for r in ["tft_ctx24h_wx_s42", "tft_ctx7d_wx_s42"]:
        if not (CKPT / f"{r}.pt").exists():
            continue
        ctx = NAME.match(r)["ctx"]
        L = CONTEXTS[ctx]
        loader = WindowLoader(data, "test", L, True, 256, False, device, 42)
        model = build_model("tft", loader.n_features, loader.n_calendar, L).to(device)
        model.load_state_dict(torch.load(CKPT / f"{r}.pt", map_location=device))
        model.eval()
        wp, wf, at = [], [], []
        with torch.no_grad():
            for xp, xf, _ in loader:
                model(xp, xf)
                wp.append(model.model.past_var_weights.mean(1).cpu())
                wf.append(model.model.future_var_weights.mean(1).cpu())
                at.append(model.model.attn_weights.cpu())
        wp, wf, at = torch.cat(wp).mean(0).numpy(), torch.cat(wf).mean(0).numpy(), torch.cat(at).mean(0).numpy()
        imp = pd.Series(wp, index=past_names).sort_values(ascending=False)
        print(f"\n{r} - past variable importance (mean selection weight):\n{imp.round(3).to_string()}")
        print(f"   total weight on weather variables: {imp[WEATHER_FEATURES].sum():.3f}")
        print("Known future variable importance:\n" +
              pd.Series(wf, index=CALENDAR_FEATURES).sort_values(ascending=False).round(3).to_string())
        imp.to_csv(TABLES / f"{r}_past_variable_importance.csv")
        Tp = at.shape[1] - at.shape[0]
        past_att = at[:, :Tp].mean(0)
        print(f"   attention over past hours: min {past_att.min():.4f}, max {past_att.max():.4f}")
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        imp[::-1].plot.barh(ax=axes[0])
        axes[0].set(title=f"TFT past variable selection weights ({ctx} context)", xlabel="mean weight")
        axes[1].plot(np.arange(-Tp, 0), past_att)
        axes[1].set(title="TFT attention on past hours (avg over test, future hours)",
                    xlabel="hours before forecast origin", ylabel="attention weight")
        savefig(fig, f"fig3_tft_interpretability_{ctx}.png")


# =============================================================================
# MAIN
# =============================================================================
def main():
    for p in (OUT, TABLES, FIGS, RUNS, CKPT):
        p.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(OUT / "log.txt")
    t0 = time.time()
    device = get_device()
    print(f"Started {time.strftime('%Y-%m-%d %H:%M:%S')} | Python {sys.version.split()[0]} | torch {torch.__version__} | "
          f"pandas {pd.__version__} | numpy {np.__version__} | device: {device}")
    if SMOKE:
        print("*** TETOUAN_SMOKE=1: developer quick test, 1 epoch / 2 batches per run. Results are NOT valid. ***")
    if device.type == "cpu":
        print("No GPU found: running on CPU. This works but is much slower (several hours or more).")
    df = load_and_clean()
    explore(df)
    data = preprocess(df)
    base, _ = run_baselines(data)
    lstm_checks(device)
    run_experiments(data, device)
    analyze(data, base, device)
    header(f"ALL DONE in {(time.time() - t0) / 3600:.2f} hours. Tables: outputs/tables  Figures: outputs/figures")


if __name__ == "__main__":
    main()
