"""
Phase 2 — Exploratory data analysis.

Each plot answers one question that drives a modelling decision.
Numbers needed for decisions are also printed, so you don't have to read them off plots.

Run from the project root:
    python -m src.data.eda
Plots are saved to plots/eda/.
"""

import matplotlib
matplotlib.use("Agg")            # write files only, never open windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.load import PROJECT_ROOT, TARGET_COL, ZONE_COLS, load_raw

OUT = PROJECT_ROOT / "plots" / "eda"
OUT.mkdir(parents=True, exist_ok=True)

# Verified dates (Morocco, 2017): Ramadan 27 May - 25 June, Eid al-Fitr 26 June.
RAMADAN_START, RAMADAN_END = pd.Timestamp("2017-05-27"), pd.Timestamp("2017-06-26")

plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight", "axes.grid": True, "grid.alpha": 0.3})


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print(f"   saved plots/eda/{name}")


def header(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


def main():
    df = load_raw()
    y = df[TARGET_COL]
    hour = df.index.hour + df.index.minute / 60

    # ---------------------------------------------------------- 1. The whole year
    header("1. Demand over the year (daily means)")
    daily = df[ZONE_COLS + [TARGET_COL]].resample("D").mean()
    fig, ax = plt.subplots(figsize=(12, 4))
    for c in ZONE_COLS + [TARGET_COL]:
        ax.plot(daily.index, daily[c], label=c, lw=1.8 if c == TARGET_COL else 1)
    ax.axvspan(RAMADAN_START, RAMADAN_END, alpha=0.15, label="Ramadan")
    ax.set(title="Daily mean consumption (units undocumented)", ylabel="consumption")
    ax.legend(ncol=5)
    save(fig, "01_year_daily_mean.png")
    monthly = df[ZONE_COLS + [TARGET_COL]].resample("MS").mean().round(0)
    monthly.index = monthly.index.strftime("%b")
    print("Monthly mean per zone:\n", monthly.to_string())

    # ------------------------------------------------- 2. Daily and weekly shape
    header("2. Daily profile by month, weekday vs weekend")
    prof = y.groupby([df.index.month, hour]).mean().unstack(0)
    fig, ax = plt.subplots(figsize=(10, 4))
    cmap = plt.get_cmap("viridis", 12)
    for m in prof.columns:
        ax.plot(prof.index, prof[m], color=cmap(m - 1), label=pd.Timestamp(2017, m, 1).strftime("%b"))
    ax.set(title="Average daily profile of total demand, by month", xlabel="hour of day", ylabel="total")
    ax.legend(ncol=6, fontsize=8)
    save(fig, "02a_daily_profile_by_month.png")

    is_weekend = df.index.dayofweek >= 5
    wk = y.groupby([is_weekend, hour]).mean().unstack(0)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(wk.index, wk[False], label="Mon-Fri")
    ax.plot(wk.index, wk[True], label="Sat-Sun")
    ax.set(title="Weekday vs weekend daily profile", xlabel="hour of day", ylabel="total")
    ax.legend()
    save(fig, "02b_weekday_weekend.png")
    by_dow = y.groupby(df.index.dayofweek).mean().round(0)
    by_dow.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    print("Mean total by day of week:\n", by_dow.to_string())
    print(f"Peak hour (yearly average profile): {y.groupby(hour).mean().idxmax():.2f}")

    # ------------------------------------------------- 3. Wind-speed anomaly
    header("3. Wind speed: two-level hypothesis")
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    axes[0].plot(df.index, df["wind_speed"], lw=0.3)
    axes[0].set(title="Wind speed over time", ylabel="wind_speed")
    axes[1].hist(df["wind_speed"], bins=200)
    axes[1].set(title="Wind speed histogram", yscale="log")
    save(fig, "03_wind_speed.png")
    high = df["wind_speed"] > 1.0
    print("Share of rows with wind_speed > 1.0, per month:")
    share = high.groupby(df.index.month).mean().round(3)
    share.index = [pd.Timestamp(2017, m, 1).strftime("%b") for m in share.index]
    print(share.to_string())
    switches = int((high != high.shift()).sum() - 1)
    print(f"Number of switches between low (<1) and high (>1) level: {switches}")

    # ------------------------------------------------- 4. Solar columns
    header("4. Solar columns: consistency checks")
    g, d = df["general_diffuse_flows"], df["diffuse_flows"]
    night = (df.index.hour < 5) | (df.index.hour >= 22)
    print(f"Rows where diffuse > general: {(d > g).sum():,} ({(d > g).mean():.1%})")
    print(f"Night (22h-05h) max general={g[night].max():.3f}, max diffuse={d[night].max():.3f}")
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    sp = g.groupby(hour).mean(), d.groupby(hour).mean()
    axes[0].plot(sp[0].index, sp[0], label="general_diffuse_flows")
    axes[0].plot(sp[1].index, sp[1], label="diffuse_flows")
    axes[0].set(title="Average daily profile of solar columns", xlabel="hour of day")
    axes[0].legend()
    idx = np.random.default_rng(0).choice(len(df), 5000, replace=False)
    axes[1].scatter(g.iloc[idx], d.iloc[idx], s=2, alpha=0.4)
    lim = max(g.max(), d.max())
    axes[1].plot([0, lim], [0, lim], "k--", lw=1, label="diffuse = general")
    axes[1].set(title="diffuse vs general (5,000-row sample)", xlabel="general", ylabel="diffuse")
    axes[1].legend()
    save(fig, "04_solar_columns.png")

    # ------------------------------------------------- 5. Weather vs demand
    header("5. Weather vs demand")
    weather = ["temperature", "humidity", "wind_speed", "general_diffuse_flows", "diffuse_flows"]
    print("Pearson correlation with total (same timestamp, descriptive only):")
    print(df[weather].corrwith(y).round(3).to_string())
    dly = df[["temperature", TARGET_COL]].resample("D").mean()
    print(f"Correlation of DAILY mean temperature with DAILY mean total: "
          f"{dly['temperature'].corr(dly[TARGET_COL]):.3f}")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sc = ax.scatter(dly["temperature"], dly[TARGET_COL], c=dly.index.month, cmap="viridis", s=12)
    fig.colorbar(sc, label="month")
    ax.set(title="Daily mean temperature vs daily mean total", xlabel="temperature", ylabel="total")
    save(fig, "05_temperature_vs_demand.png")

    # ------------------------------------------------- 6. Autocorrelation
    header("6. Autocorrelation (chooses the seasonal-naive period)")
    lags = np.arange(0, 1008 + 1, 3)          # up to 7 days, every 30 min
    acf = np.array([y.autocorr(int(l)) for l in lags])
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(lags / 144, acf)
    for k in range(1, 8):
        ax.axvline(k, color="grey", lw=0.6, ls=":")
    ax.set(title="Autocorrelation of total demand", xlabel="lag (days)", ylabel="ACF")
    save(fig, "06_autocorrelation.png")
    for name, lag in [("1 hour", 6), ("6 hours", 36), ("12 hours", 72), ("1 day", 144), ("7 days", 1008)]:
        print(f"   ACF at lag {name:<8} ({lag:>4} steps): {y.autocorr(lag):.4f}")

    # ------------------------------------------------- 7. Ramadan
    header("7. Ramadan vs the surrounding weeks")
    before = (df.index >= RAMADAN_START - pd.Timedelta(days=21)) & (df.index < RAMADAN_START)
    during = (df.index >= RAMADAN_START) & (df.index < RAMADAN_END)
    after = (df.index >= RAMADAN_END) & (df.index < RAMADAN_END + pd.Timedelta(days=21))
    fig, ax = plt.subplots(figsize=(10, 4))
    for mask, lab in [(before, "3 weeks before"), (during, "Ramadan"), (after, "3 weeks after")]:
        p = y[mask].groupby(hour[mask]).mean()
        ax.plot(p.index, p, label=lab)
        print(f"   {lab:<15} mean={y[mask].mean():>9.0f}   peak hour={p.idxmax():5.2f}   "
              f"night (00-04h) mean={y[mask & (df.index.hour < 4)].mean():>9.0f}")
    ax.set(title="Average daily profile: before, during and after Ramadan 2017",
           xlabel="hour of day", ylabel="total")
    ax.legend()
    save(fig, "07_ramadan_profile.png")

    print("\nDone. Open plots/eda/ and share the terminal output plus plots 01, 02a, 03, 04, 06, 07.")


if __name__ == "__main__":
    main()
