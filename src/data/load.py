"""
Single entry point for loading the raw Tetouan data.
Every later phase (EDA, preprocessing, training) imports load_raw() from here,
so parsing and column naming are defined in exactly one place.
"""

import re
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "Tetuan City power consumption.csv"

# Verified in Phase 1: month-first, every timestamp parses, regular 10-min grid.
DATETIME_FORMAT = "%m/%d/%Y %H:%M"

ZONE_COLS = ["zone_1", "zone_2", "zone_3"]
WEATHER_COLS = ["temperature", "humidity", "wind_speed", "general_diffuse_flows", "diffuse_flows"]
TARGET_COL = "total"


def _clean(name: str) -> str:
    name = re.sub(r"\s+", " ", name.strip()).lower().replace(" ", "_")
    return name.replace("_power_consumption", "")   # zone_1_power_consumption -> zone_1


def load_raw(path: Path = RAW_CSV) -> pd.DataFrame:
    """Return a DataFrame indexed by timestamp, with clean names and a 'total' column."""
    df = pd.read_csv(path)
    df.columns = [_clean(c) for c in df.columns]
    df["datetime"] = pd.to_datetime(df["datetime"], format=DATETIME_FORMAT)
    df = df.set_index("datetime").sort_index()
    df[TARGET_COL] = df[ZONE_COLS].sum(axis=1)

    # Cheap guard: fail loudly if the file ever stops matching what Phase 1 verified.
    assert df.index.is_unique, "duplicate timestamps"
    assert (df.index.to_series().diff().dropna() == pd.Timedelta("10min")).all(), "irregular steps"
    return df
