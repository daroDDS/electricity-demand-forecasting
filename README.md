# Multi-Horizon Electricity Demand Forecasting with Deep Learning

**LSTM (from scratch) vs PatchTST vs Temporal Fusion Transformer on the Tetouan dataset**

Daro Dieng SARR · Dakar American University of Science and Technology (DAUST) · Deep Learning final project (CS4212)

This project compares a recurrent model and two Transformer-based models for forecasting the total electricity demand of Tetouan (Morocco) from 10 minutes to 24 hours ahead, using one year of 10-minute measurements (52,416 observations). All models share one leak-free pipeline and are trained with three random seeds each.

## Key results (test set, mean ± std over 3 seeds)

| Model (best configuration) | MAE 1 h | MAE 6 h | MAE 24 h |
|---|---|---|---|
| Seasonal naive (weekly) | 2,134 | 2,131 | 2,117 |
| LSTM, from scratch (24 h history) | 1,306 ± 36 | 1,630 ± 10 | 1,722 ± 16 |
| TFT (24 h history) | 1,412 ± 35 | 1,690 ± 36 | 1,814 ± 98 |
| **PatchTST (7 d history)** | **827 ± 143** | **1,236 ± 53** | **1,606 ± 58** |

- All deep models beat the baseline; PatchTST with a 7-day history is the most accurate at every horizon.
- A longer history improves PatchTST (−13% at 24 h) but degrades the models with a recurrent encoder (LSTM +11%, TFT +34%).
- Past weather observations never improved the forecasts.
- Per-window normalisation (RevIN) reduced the LSTM's error by 35%.

Full details: [report](docs/report.pdf) · [presentation](docs/presentation.pdf)

## Repository structure

```
src/
  config.py              all project decisions (horizons, splits, features, Ramadan dates)
  metrics.py             MAE, RMSE, sMAPE by horizon
  run_baseline.py        splits + seasonal-naive baselines
  train.py               shared training and evaluation harness for every deep model
  analyze.py             final tables, error analysis, compute cost, TFT interpretability, figures
  data/
    inspect_raw.py       dataset verification
    eda.py               exploratory analysis and plots
    load.py              single loader for the raw file
    preprocess.py        leak-free preprocessing (split by day, scaler fitted on training rows)
    windows.py           fast batching of forecast windows
  models/
    baseline.py          seasonal naive
    lstm_scratch.py      LSTM written from scratch (no nn.LSTM)
    revin.py             reversible instance normalisation
    patchtst.py          PatchTST
    tft.py               compact Temporal Fusion Transformer
tests/
  test_lstm_scratch.py   equivalence test vs torch.nn.LSTM + speed benchmark
docs/                    report and presentation
```

## How to run

From the repository root:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Data: download and unzip into data/raw/
mkdir -p data/raw
curl -L -o data/raw/tetouan.zip "https://archive.ics.uci.edu/static/public/849/power+consumption+of+tetouan+city.zip"
unzip data/raw/tetouan.zip -d data/raw/ && rm data/raw/tetouan.zip

# 2. Data verification and exploration
python -m src.data.inspect_raw
python -m src.data.eda

# 3. Splits and baselines
python -m src.run_baseline

# 4. LSTM-from-scratch correctness test and benchmark
python -m tests.test_lstm_scratch

# 5. Training: every model / history / weather setting, 3 seeds
for s in 42 1 2; do
  for ctx in 24h 7d; do
    for wx in 0 1; do
      python -m src.train --model lstm --context $ctx --weather $wx --seed $s
      python -m src.train --model tft  --context $ctx --weather $wx --seed $s
    done
    python -m src.train --model patchtst --context $ctx --weather 0 --seed $s
  done
done
# RevIN ablation
python -m src.train --model lstm --context 24h --weather 0 --revin 0
python -m src.train --model lstm --context 24h --weather 1 --revin 0

# 6. Final tables and figures
python -m src.analyze
```

Results go to `results/` (per-run metrics and summary tables) and `plots/` (figures); model weights to `checkpoints/`. TFT's learning rate (3e-4) was selected on validation from {1e-3, 3e-4}; to repeat that check, run `python -m src.train --model tft --context 24h --weather 0 --lr 1e-3` and compare the validation MAE.

Training took about 3.5 hours in total on a MacBook Pro M4 (Apple MPS GPU), which `train.py` uses automatically. Seeds are fixed, but GPU computations are not bit-exact across machines, so individual numbers may differ slightly from the report.

## Data

Salam, A. and El Hibaoui, A. (2018). *Power Consumption of Tetouan City* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5B034 (CC BY 4.0).

## AI disclosure

A generative AI assistant, Claude (Anthropic), was used throughout this project as a tutor and technical assistant: to discuss and refine the research questions and experimental design, to explain the architectures, to draft and debug the code, to help interpret results, and to draft parts of the report.
