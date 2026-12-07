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

## Repository contents

| File | Description |
|---|---|
| `code.py` | The whole project in one script: data download, verification and cleaning, exploratory analysis, preprocessing, baselines, LSTM correctness test, training of all models, evaluation and figures |
| `dataset.csv` | Download link of the UCI "Power Consumption of Tetouan City" dataset (fetched automatically by `code.py`) |
| `requirements.txt` | Python dependencies |
| `docs/report.pdf` | Final report |
| `docs/presentation.pdf` | Presentation slides |

## How to run

```bash
pip install -r requirements.txt
python code.py
```

On its first run, `code.py` downloads the dataset into `data/`, then writes tables, figures, per-run results and a full log to `outputs/`. The script is resumable: finished training runs are skipped if it is run again.

Training took about 3.5 hours in total on a MacBook Pro M4 (Apple MPS GPU). A CUDA or Apple GPU is used automatically; CPU-only runs are much slower. Seeds are fixed, but GPU computations are not bit-exact across machines, so individual numbers may differ slightly from the report.

## Data

Salam, A. and El Hibaoui, A. (2018). *Power Consumption of Tetouan City* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5B034 (CC BY 4.0).

## AI disclosure

A generative AI assistant, Claude (Anthropic), was used throughout this project as a tutor and technical assistant: to discuss and refine the research questions and experimental design, to explain the architectures, to draft and debug the code, to help interpret results, and to draft parts of the report.
