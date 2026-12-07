"""
Phase 7 — Final analysis: tables, plots, error analysis, compute cost, TFT interpretability.

Reads only what training saved (results/runs/*, results/all_runs.csv, baseline files).
Model selection for the "best configuration" of each model uses VALIDATION 24h MAE
(mean over seeds) — the test set is only reported, never used to choose.

Run from the project root:
    python -m src.analyze
Outputs: results/final/*.csv and plots/final/*.png
"""

import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src import config as C
from src.data.load import PROJECT_ROOT
from src.data.preprocess import build, gather
from src.models.baseline import seasonal_naive

RES, RUNS = PROJECT_ROOT / "results", PROJECT_ROOT / "results" / "runs"
OUT_T, OUT_P = RES / "final", PROJECT_ROOT / "plots" / "final"
OUT_T.mkdir(parents=True, exist_ok=True)
OUT_P.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight", "axes.grid": True, "grid.alpha": 0.3})
pd.set_option("display.width", 160)

NAME = re.compile(r"^(?P<model>lstm|patchtst|tft)_ctx(?P<ctx>24h|7d)_(?P<wx>wx|nowx)_s(?P<seed>\d+)(?P<norevin>_norevin)?$")
LABEL = {"lstm": "LSTM (scratch)", "patchtst": "PatchTST", "tft": "TFT", "naive_weekly": "Seasonal naive (weekly)"}


def header(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


def save(fig, name):
    fig.savefig(OUT_P / name)
    plt.close(fig)
    print(f"   saved plots/final/{name}")


# ------------------------------------------------------------------ 1. tables
def load_runs() -> pd.DataFrame:
    d = pd.read_csv(RES / "all_runs.csv")
    d = d.drop(columns=["model"])                                       # was the run name
    parts = d["run"].str.extract(NAME)
    d = pd.concat([d, parts], axis=1).dropna(subset=["model"])          # drops SMOKE runs
    d["revin"] = d["norevin"].isna()
    d["config"] = d["model"] + "_ctx" + d["ctx"] + "_" + d["wx"] + np.where(d["revin"], "", "_norevin")
    return d


def summary_table(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby(["config", "model", "ctx", "wx", "revin", "split", "horizon"])
    t = g[["MAE", "RMSE", "sMAPE"]].agg(["mean", "std"]).reset_index()
    t.columns = ["_".join(c).strip("_") for c in t.columns]
    t["n_seeds"] = g.size().values
    base = pd.read_csv(RES / "baseline_metrics.csv")
    base = base.rename(columns={"model": "config", "MAE": "MAE_mean", "RMSE": "RMSE_mean", "sMAPE": "sMAPE_mean"})
    base["model"], base["n_seeds"] = base["config"], 1
    return pd.concat([t, base], ignore_index=True)


def best_configs(t: pd.DataFrame) -> dict:
    v = t[(t.split == "val") & (t.horizon == "24h") & t.model.isin(["lstm", "patchtst", "tft"]) & (t.revin == True)]
    return {m: g.loc[g.MAE_mean.idxmin(), "config"] for m, g in v.groupby("model")}


def fmt(mean, std):
    return f"{mean:,.0f}" if pd.isna(std) else f"{mean:,.0f} ± {std:,.0f}"


# --------------------------------------------------------------- helpers
def run_dirs(config):
    return sorted(p for p in RUNS.glob(f"{config}_s*") if NAME.match(p.name) and
                  (("_norevin" in p.name) == config.endswith("_norevin")))


def mean_test_pred(config):
    preds = [np.load(p / "test_pred.npy") for p in run_dirs(config)]
    return np.mean(preds, axis=0)


# ------------------------------------------------------------------ main
def main():
    header("1. Results table (TEST, mean ± std over seeds)")
    d = load_runs()
    t = summary_table(d)
    t.to_csv(OUT_T / "summary_all.csv", index=False)
    test = t[t.split == "test"].copy()
    test["MAE"] = [fmt(m, s) for m, s in zip(test.MAE_mean, test.MAE_std)]
    test["sMAPE%"] = test.sMAPE_mean.round(2)
    pv = test.pivot_table(index=["config", "n_seeds"], columns="horizon", values="MAE", aggfunc="first")
    pv = pv[["1h", "6h", "24h"]]
    print(pv.to_string())
    pv.to_csv(OUT_T / "test_mae_table.csv")
    sm = test.pivot_table(index="config", columns="horizon", values="sMAPE%")[["1h", "6h", "24h"]]
    sm.to_csv(OUT_T / "test_smape_table.csv")
    print("\nTest sMAPE (%):\n", sm.to_string())

    best = best_configs(t)
    print("\nBest configuration per model (chosen on VALIDATION 24h MAE):", best)
    (OUT_T / "best_configs.json").write_text(json.dumps(best, indent=2))

    # ---------------------------------------------------------- data for plots
    data = build()
    idx, y = data["index"], data["y_raw"]
    o_test = data["origins"]["test"]
    y_test = gather(y, o_test, 0, C.HORIZON)
    preds = {m: mean_test_pred(c) for m, c in best.items()}            # seed-averaged forecasts
    preds["naive_weekly"] = seasonal_naive(y, o_test, 7 * C.STEPS_PER_DAY, C.HORIZON)

    # ------------------------------------------------- 2. error vs lead time
    header("2. Error growth with lead time (best configs)")
    fig, ax = plt.subplots(figsize=(10, 4))
    for m, p in preds.items():
        ax.plot(np.arange(1, C.HORIZON + 1) / 6, np.abs(y_test - p).mean(0), label=LABEL[m])
    ax.set(title="Test MAE by forecast lead time", xlabel="lead time (hours)", ylabel="MAE")
    ax.legend()
    save(fig, "01_mae_by_lead_time.png")

    # ---------------------------------------- 3. context & weather experiments
    header("3. Experiments 2-3: context length and weather (test 24h MAE)")
    e = t[(t.split == "test") & (t.horizon == "24h") & t.model.isin(["lstm", "patchtst", "tft"]) & (t.revin == True)]
    fig, ax = plt.subplots(figsize=(9, 4))
    combos = [("24h", "nowx"), ("7d", "nowx"), ("24h", "wx"), ("7d", "wx")]
    w = 0.2
    for i, (ctx, wx) in enumerate(combos):
        vals = [e[(e.model == m) & (e.ctx == ctx) & (e.wx == wx)] for m in ["lstm", "patchtst", "tft"]]
        mu = [v.MAE_mean.iloc[0] if len(v) else np.nan for v in vals]
        sd = [v.MAE_std.iloc[0] if len(v) else np.nan for v in vals]
        ax.bar(np.arange(3) + (i - 1.5) * w, mu, w, yerr=np.nan_to_num(sd), capsize=3,
               label=f"context {ctx}, {'with' if wx == 'wx' else 'no'} weather")
    bl = t[(t.config == "naive_weekly") & (t.split == "test") & (t.horizon == "24h")].MAE_mean.iloc[0]
    ax.axhline(bl, color="k", ls="--", lw=1, label="seasonal naive (weekly)")
    ax.set_xticks(range(3), [LABEL[m] for m in ["lstm", "patchtst", "tft"]])
    ax.set(title="Test 24h MAE by context length and weather (error bars: std over seeds)", ylabel="MAE")
    ax.legend(fontsize=8)
    save(fig, "02_context_weather.png")
    print(e[["config", "MAE_mean", "MAE_std", "n_seeds"]].round(0).to_string(index=False))

    # ------------------------------------------------- 4. forecast vs actual
    header("4. Forecast vs actual examples")
    fig, axes = plt.subplots(2, 1, figsize=(11, 7))
    for ax, day in zip(axes, ["2017-11-20", "2017-12-17"]):            # a Monday and a Sunday
        pos = np.where(idx[o_test] == pd.Timestamp(day))[0]
        if not len(pos):
            continue
        k = pos[0]
        tt = idx[o_test[k]: o_test[k] + C.HORIZON]
        ax.plot(tt, y_test[k], "k", lw=2, label="actual")
        for m, p in preds.items():
            ax.plot(tt, p[k], lw=1.2, label=LABEL[m])
        ax.set(title=f"24-hour forecast issued {day} 00:00 ({pd.Timestamp(day).day_name()})", ylabel="total")
    axes[0].legend(fontsize=8, ncol=5)
    save(fig, "03_forecast_vs_actual.png")

    # ------------------------------------------------- 5. error analysis
    header("5. Error analysis on test (24h horizon, best configs)")
    tgt_time = idx[(o_test[:, None] + np.arange(C.HORIZON)).ravel()]
    hours = np.asarray(tgt_time.hour).reshape(y_test.shape)
    weekend = (np.asarray(tgt_time.dayofweek) >= 5).reshape(y_test.shape)
    hi, lo = np.quantile(y_test, 0.9), np.quantile(y_test, 0.1)
    rows = []
    for m, p in preds.items():
        err = np.abs(y_test - p)
        rows.append({"model": LABEL[m], "all": err.mean(),
                     "peak (top 10% demand)": err[y_test >= hi].mean(),
                     "low (bottom 10%)": err[y_test <= lo].mean(),
                     "weekday": err[~weekend].mean(), "weekend": err[weekend].mean(),
                     "bias (pred - actual)": (p - y_test).mean()})
    ea = pd.DataFrame(rows).set_index("model").round(0)
    print(ea.to_string())
    ea.to_csv(OUT_T / "error_analysis.csv")
    fig, ax = plt.subplots(figsize=(10, 4))
    for m, p in preds.items():
        err = np.abs(y_test - p)
        ax.plot(range(24), [err[hours == h].mean() for h in range(24)], marker="o", ms=3, label=LABEL[m])
    ax.set(title="Test MAE by hour of day of the forecast target", xlabel="hour of day", ylabel="MAE")
    ax.legend()
    save(fig, "04_mae_by_hour.png")

    # ------------------------------------------------- 6. compute cost
    header("6. Computational cost (seed 42 runs, Apple M4, MPS)")
    cost = []
    for p in sorted(RUNS.glob("*_s42")):
        if NAME.match(p.name):
            m = json.loads((p / "meta.json").read_text())
            cost.append({"run": p.name, "params": m["n_params"], "epochs": m["epochs_run"],
                         "train_min": round(m["train_total_sec"] / 60, 1),
                         "sec_per_epoch": round(m["train_total_sec"] / m["epochs_run"], 1),
                         "test_inference_sec": m["test_inference_sec"]})
    cost = pd.DataFrame(cost)
    print(cost.to_string(index=False))
    cost.to_csv(OUT_T / "compute_cost.csv", index=False)

    # ------------------------------------------------- 7. TFT interpretability
    header("7. TFT interpretability (variable selection + attention)")
    tft_runs = [r for r in ["tft_ctx24h_wx_s42", "tft_ctx7d_wx_s42"] if (PROJECT_ROOT / "checkpoints" / f"{r}.pt").exists()]
    if not tft_runs:
        print("   no TFT weather checkpoints found; skipped")
    from src.data.windows import WindowLoader
    from src.models.revin import RevIN
    from src.models.tft import TFT
    past_names = ["demand"] + C.CALENDAR_FEATURES + C.WEATHER_FEATURES
    for r in tft_runs:
        ctx = NAME.match(r)["ctx"]
        L = C.CONTEXTS[ctx]
        loader = WindowLoader(data, "test", L, True, 256, False, torch.device("cpu"))
        model = RevIN(TFT(loader.n_features, loader.n_calendar, L, C.HORIZON))
        model.load_state_dict(torch.load(PROJECT_ROOT / "checkpoints" / f"{r}.pt", map_location="cpu"))
        model.eval()
        wp, wf, at = [], [], []
        with torch.no_grad():
            for xp, xf, _, _ in loader:
                model(xp, xf)
                wp.append(model.model.past_var_weights.mean(1))
                wf.append(model.model.future_var_weights.mean(1))
                at.append(model.model.attn_weights)
        wp = torch.cat(wp).mean(0).numpy()
        wf = torch.cat(wf).mean(0).numpy()
        at = torch.cat(at).mean(0).numpy()                      # (Tf, Tp+Tf)
        imp = pd.Series(wp, index=past_names).sort_values(ascending=False)
        print(f"\n{r} — past variable importance (mean selection weight):\n{imp.round(3).to_string()}")
        print("Future (known) variable importance:\n",
              pd.Series(wf, index=C.CALENDAR_FEATURES).sort_values(ascending=False).round(3).to_string())
        imp.to_csv(OUT_T / f"{r}_past_variable_importance.csv")

        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        imp[::-1].plot.barh(ax=axes[0])
        axes[0].set(title=f"TFT past variable selection weights ({ctx} context)", xlabel="mean weight")
        Tp = at.shape[1] - at.shape[0]
        rel = np.arange(-Tp, 0)
        axes[1].plot(rel, at[:, :Tp].mean(0))
        axes[1].set(title="TFT attention on past hours (avg over test, future hours)",
                    xlabel="hours before forecast origin", ylabel="attention weight")
        save(fig, f"05_tft_interpretability_{ctx}.png")


if __name__ == "__main__":
    main()
