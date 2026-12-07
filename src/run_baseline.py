"""
Phase 3 — Build the leak-free dataset and evaluate the seasonal-naive baselines.

The period (daily = 144 vs weekly = 1008) is chosen on VALIDATION 24h MAE,
then reported on TEST. The test set is never used to make a choice.

Run from the project root:
    python -m src.run_baseline
"""

import numpy as np
import pandas as pd

from src import config as C
from src.data.load import PROJECT_ROOT
from src.data.preprocess import build, gather
from src.metrics import horizon_table, per_step_mae
from src.models.baseline import seasonal_naive

RESULTS = PROJECT_ROOT / "results"


def main():
    data = build(save_info=True)
    y = data["y_raw"]                     # baselines work directly in original units

    tables, steps = [], {}
    for name, period in [("naive_daily", C.STEPS_PER_DAY), ("naive_weekly", 7 * C.STEPS_PER_DAY)]:
        for split in ["val", "test"]:
            o = data["origins"][split]
            y_true = gather(y, o, 0, C.HORIZON)
            y_pred = seasonal_naive(y, o, period, C.HORIZON)
            tables.append(horizon_table(y_true, y_pred, name, split))
            steps[f"{name}_{split}"] = per_step_mae(y_true, y_pred)

    res = pd.concat(tables, ignore_index=True)
    pd.set_option("display.width", 120)
    print("\n" + res.round({"MAE": 1, "RMSE": 1, "sMAPE": 3}).to_string(index=False))

    val24 = res[(res.split == "val") & (res.horizon == "24h")].set_index("model")["MAE"]
    best = val24.idxmin()
    print(f"\nSelected on validation (24h MAE): {best}")

    RESULTS.mkdir(exist_ok=True)
    res.to_csv(RESULTS / "baseline_metrics.csv", index=False)
    pd.DataFrame(steps, index=np.arange(1, C.HORIZON + 1)).to_csv(RESULTS / "baseline_per_step_mae.csv")
    (RESULTS / "baseline_selected.txt").write_text(best + "\n")
    print("Saved results/baseline_metrics.csv, baseline_per_step_mae.csv, baseline_selected.txt")


if __name__ == "__main__":
    main()
