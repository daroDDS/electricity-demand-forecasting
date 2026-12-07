"""
Phase 1 — Raw dataset inspection for the Tetouan power-consumption dataset.

Goal: produce FACTS about the raw file before we make any modelling decision.
This script does not modify or clean the data. It only measures it.

Run from the project root:
    python -m src.data.inspect_raw

Output:
    - a readable report printed to the terminal
    - results/phase1_inspection.json (machine-readable copy, for the report/appendix)
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Paths and constants
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
REPORT_PATH = PROJECT_ROOT / "results" / "phase1_inspection.json"

EXPECTED_STEP = pd.Timedelta(minutes=10)   # documented sampling interval
STEPS_PER_DAY = 144                         # 24 h * 6 steps/h
COURSE_MIN_ROWS = 50_000                    # course requirement

# We do not know the timestamp format for certain, so we test several and
# keep the one that parses everything AND yields regular 10-minute steps.
CANDIDATE_FORMATS = [
    "%m/%d/%Y %H:%M",      # US month-first, e.g. 1/13/2017 0:10
    "%d/%m/%Y %H:%M",      # day-first,      e.g. 13/1/2017 0:10
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
]


def section(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def find_csv() -> Path:
    csvs = sorted(RAW_DIR.glob("*.csv"))
    if len(csvs) != 1:
        sys.exit(f"Expected exactly one CSV in {RAW_DIR}, found: {[c.name for c in csvs]}")
    return csvs[0]


def clean_column_name(name: str) -> str:
    """'Zone 2  Power Consumption ' -> 'zone_2_power_consumption'."""
    name = re.sub(r"\s+", " ", name.strip()).lower()
    return name.replace(" ", "_")


def parse_datetime(raw: pd.Series):
    """Try each candidate format; score = (fewest unparsed, most 10-min steps in file order)."""
    scores, best = {}, None
    for fmt in CANDIDATE_FORMATS:
        ts = pd.to_datetime(raw, format=fmt, errors="coerce")
        n_unparsed = int(ts.isna().sum())
        diffs = ts.diff().dropna()
        frac_regular = float((diffs == EXPECTED_STEP).mean()) if len(diffs) else 0.0
        scores[fmt] = {"unparsed": n_unparsed, "frac_10min_steps_in_file_order": round(frac_regular, 6)}
        key = (-n_unparsed, frac_regular)
        if best is None or key > best[0]:
            best = (key, fmt, ts)
    _, fmt, ts = best
    if ts.isna().all():
        sys.exit(f"No candidate format parsed the timestamps. First raw values: {raw.head().tolist()}")
    return ts, fmt, scores


def longest_constant_run(s: pd.Series) -> int:
    """Length of the longest stretch of identical consecutive values (stuck-sensor check)."""
    run_id = s.ne(s.shift()).cumsum()
    return int(s.groupby(run_id).size().max())


def main() -> None:
    path = find_csv()
    report = {"file": path.name, "file_size_mb": round(path.stat().st_size / 1e6, 3)}

    # ------------------------------------------------------------------ 1. Load
    section("1. FILE AND COLUMNS")
    df = pd.read_csv(path)
    print(f"File: {path.name}  ({report['file_size_mb']} MB)")
    print(f"Shape (rows, columns): {df.shape}")
    # repr() reveals hidden whitespace in the original column names
    print("Raw column names (repr shows hidden spaces):")
    for c in df.columns:
        print(f"   {c!r}")
    report["raw_columns"] = list(df.columns)
    report["n_rows"], report["n_columns"] = int(df.shape[0]), int(df.shape[1])

    df.columns = [clean_column_name(c) for c in df.columns]
    print("\nCleaned column names:", list(df.columns))
    print("\nFirst 3 rows:\n", df.head(3).to_string())
    print("\nLast 3 rows:\n", df.tail(3).to_string())
    print("\nDtypes:\n", df.dtypes.to_string())

    # ------------------------------------------------------------- 2. Timestamps
    section("2. TIMESTAMPS")
    dt_cols = [c for c in df.columns if "date" in c or "time" in c]
    if len(dt_cols) != 1:
        sys.exit(f"Could not identify a single datetime column: {dt_cols}")
    dt_col = dt_cols[0]
    raw_ts = df[dt_col].astype(str)
    print("Example raw timestamp strings:", raw_ts.iloc[[0, 1, 2, 200, -1]].tolist())

    ts, fmt, fmt_scores = parse_datetime(raw_ts)
    print("Format scores:")
    for f, sc in fmt_scores.items():
        print(f"   {f:<20} {sc}")
    print(f"Chosen format: {fmt}")
    df[dt_col] = ts

    start, end = ts.min(), ts.max()
    grid = pd.date_range(start, end, freq=EXPECTED_STEP)
    ts_set = pd.DatetimeIndex(ts.dropna().unique())
    missing_ts = grid.difference(ts_set)
    off_grid = int((ts.dropna() != ts.dropna().dt.floor("10min")).sum())

    sorted_diffs = ts.sort_values().diff().dropna()
    diff_counts = sorted_diffs.value_counts().head(10)

    per_day = ts.dt.date.value_counts().sort_index()
    incomplete_days = per_day[per_day != STEPS_PER_DAY]

    t = {
        "chosen_format": fmt,
        "format_scores": fmt_scores,
        "unparsed_timestamps": int(ts.isna().sum()),
        "start": str(start),
        "end": str(end),
        "span_days": round((end - start) / pd.Timedelta(days=1), 4),
        "sorted_in_file": bool(ts.is_monotonic_increasing),
        "expected_rows_on_10min_grid": int(len(grid)),
        "missing_grid_timestamps": int(len(missing_ts)),
        "first_missing_timestamps": [str(x) for x in missing_ts[:10]],
        "off_grid_timestamps": off_grid,
        "duplicate_timestamps": int(ts.duplicated().sum()),
        "step_size_counts_top10": {str(k): int(v) for k, v in diff_counts.items()},
        "n_calendar_days": int(len(per_day)),
        "days_without_144_rows": {str(k): int(v) for k, v in incomplete_days.items()},
    }
    report["timestamps"] = t
    for k, v in t.items():
        if k != "format_scores":
            print(f"   {k}: {v}")

    # ------------------------------------------------- 3. Missing values / duplicates
    section("3. MISSING VALUES AND DUPLICATE ROWS")
    na = df.isna().sum()
    report["missing_values_per_column"] = {c: int(v) for c, v in na.items()}
    report["duplicate_full_rows"] = int(df.duplicated().sum())
    print("Missing values per column:\n", na.to_string())
    print(f"Fully duplicated rows: {report['duplicate_full_rows']}")

    # --------------------------------------------------------- 4. Numeric summary
    section("4. NUMERIC SUMMARY (units are NOT documented on UCI: do not assume)")
    num = df.select_dtypes(include="number")
    non_numeric = [c for c in df.columns if c not in num.columns and c != dt_col]
    if non_numeric:
        print("WARNING: non-numeric columns besides the timestamp:", non_numeric)
    report["non_numeric_columns"] = non_numeric
    desc = num.describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T
    print(desc.round(3).to_string())
    report["describe"] = desc.round(6).to_dict(orient="index")

    # ------------------------------------------------------ 5. Data-quality checks
    section("5. DATA-QUALITY FLAGS (flagged only, nothing is removed)")
    quality = {}
    for c in num.columns:
        s = num[c]
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        quality[c] = {
            "n_negative": int((s < 0).sum()),
            "n_zero": int((s == 0).sum()),
            "longest_constant_run_steps": longest_constant_run(s),
            "n_outside_1.5_IQR": int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()),
            "n_outside_3_IQR": int(((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).sum()),
        }
    qdf = pd.DataFrame(quality).T
    print(qdf.to_string())
    print("Note: long zero runs in the solar 'diffuse flow' columns are expected at night.")
    report["quality_flags"] = quality

    # --------------------------------------------------------------- 6. Zones/total
    section("6. ZONES AND TOTAL DEMAND")
    zone_cols = [c for c in num.columns if c.startswith("zone")]
    print("Zone columns:", zone_cols)
    if zone_cols:
        total = num[zone_cols].sum(axis=1)
        share = (num[zone_cols].sum() / total.sum()).round(4)
        corr = num[zone_cols].corr().round(4)
        print("Share of total consumption per zone:\n", share.to_string())
        print("Correlation between zones:\n", corr.to_string())
        print("Total (sum of zones) summary:\n", total.describe().round(3).to_string())
        report["zones"] = {
            "columns": zone_cols,
            "share_of_total": share.to_dict(),
            "correlation": corr.to_dict(),
            "total_describe": total.describe().round(6).to_dict(),
        }

    # ------------------------------------------------------------ 7. Requirement
    section("7. COURSE REQUIREMENT")
    ok = report["n_rows"] > COURSE_MIN_ROWS
    report["meets_50k_requirement"] = bool(ok)
    print(f"Rows = {report['n_rows']:,}  ->  > {COURSE_MIN_ROWS:,}?  {ok}")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\nSaved machine-readable report to {REPORT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
