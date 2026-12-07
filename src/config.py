"""
Project-wide constants. Every decision taken in Phases 1-2 is recorded here,
so the report and the code can never disagree.
"""

import pandas as pd

SEED = 42

# ---- Time resolution (verified in Phase 1: regular 10-minute grid) ----
STEPS_PER_HOUR = 6
STEPS_PER_DAY = 144

# ---- Forecasting task ----
HORIZON = 144                                   # every model outputs 24 h = 144 steps
HORIZONS = {"1h": 6, "6h": 36, "24h": 144}      # evaluated on steps 1..h
CONTEXTS = {"24h": 144, "7d": 1008}             # Experiment 2
MAX_CONTEXT = max(CONTEXTS.values())            # same forecast origins for both contexts (fairness)
EVAL_STRIDE = STEPS_PER_HOUR                    # one forecast issued every hour, on the hour

# ---- Chronological split, by whole days (364 days -> 255 / 55 / 54) ----
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15

# ---- Features ----
TARGET = "total"
# wind_speed excluded: two-level signal (~0.08 vs ~4.9), 130 switches, not physically plausible (Phase 2)
WEATHER_FEATURES = ["temperature", "humidity", "general_diffuse_flows", "diffuse_flows"]
# Known in advance from the calendar -> legitimate as FUTURE inputs.
# No month / day-of-year feature: with one year of data, test months (Nov-Dec) would be extrapolation.
CALENDAR_FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_ramadan"]

# Verified dates (Morocco): Ramadan began Sat 27 May 2017, Eid al-Fitr Mon 26 June 2017.
RAMADAN_START = pd.Timestamp("2017-05-27")
RAMADAN_END = pd.Timestamp("2017-06-26")       # exclusive
