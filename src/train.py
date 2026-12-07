"""
Shared training + evaluation harness for every deep model.

Same data, windows, loss, optimiser, early stopping and metrics for all models,
so differences in results come from the architectures, not from the pipeline.

Examples (from the project root):
    # smoke test: 1 epoch, 10 batches, prints time per batch
    python -m src.train --model lstm --context 7d --weather 0 --epochs 1 --max-batches 10
    # real run
    python -m src.train --model lstm --context 24h --weather 0
"""

import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import torch

from src import config as C
from src.data.load import PROJECT_ROOT
from src.data.preprocess import build, gather
from src.data.windows import WindowLoader
from src.metrics import horizon_table, mae, per_step_mae

RESULTS = PROJECT_ROOT / "results"
# Learning rates recommended by the original papers / official code (not tuned on our test set).
MODEL_LR = {"lstm": 1e-3, "patchtst": 1e-4, "tft": 3e-4}  # selected on validation from {1e-3, 3e-4}
CKPT = PROJECT_ROOT / "checkpoints"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["lstm", "patchtst", "tft"], required=True)
    p.add_argument("--context", choices=list(C.CONTEXTS), required=True)
    p.add_argument("--weather", type=int, choices=[0, 1], required=True)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=None, help="default: model-specific (see MODEL_LR)")
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lstm-patch", type=int, default=6, help="10-min steps per LSTM token (6 = 1 hour)")
    p.add_argument("--train-stride", type=int, default=1, help="1 = every 10-min origin; 3 = every 30 min")
    p.add_argument("--patience", type=int, default=8, help="early stopping patience (epochs)")
    p.add_argument("--clip", type=float, default=1.0, help="gradient-norm clipping")
    p.add_argument("--seed", type=int, default=C.SEED)
    p.add_argument("--device", default="auto", help="auto | mps | cpu")
    p.add_argument("--revin", type=int, choices=[0, 1], default=1, help="per-window normalisation (all models)")
    p.add_argument("--max-batches", type=int, default=0, help=">0: smoke test, stop each epoch early")
    return p.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)       # MPS kernels are not guaranteed bit-exact; we report seed variance instead


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)


def build_model(args, n_features: int, n_calendar: int, context: int):
    if args.model == "lstm":
        from src.models.lstm_scratch import LSTMForecaster
        model = LSTMForecaster(n_features, args.hidden, args.layers, args.dropout, C.HORIZON,
                               patch=args.lstm_patch)
    elif args.model == "patchtst":
        from src.models.patchtst import PatchTST
        model = PatchTST(context, C.HORIZON)
    elif args.model == "tft":
        from src.models.tft import TFT
        model = TFT(n_features, n_calendar, context, C.HORIZON)
    else:
        raise ValueError(args.model)
    if args.revin:
        from src.models.revin import RevIN
        model = RevIN(model)
    return model


@torch.no_grad()
def predict(model, loader, scaler) -> np.ndarray:
    model.eval()
    out = [model(xp, xf).float().cpu().numpy() for xp, xf, _, _ in loader]
    return scaler.inverse_target(np.concatenate(out))     # back to original units


def save_run(run, res_rows, steps, history, test_pred, test_origins, meta):
    d = RESULTS / "runs" / run
    d.mkdir(parents=True, exist_ok=True)
    res_rows.to_csv(d / "metrics.csv", index=False)
    pd.DataFrame(steps, index=np.arange(1, C.HORIZON + 1)).to_csv(d / "per_step_mae.csv")
    pd.DataFrame(history).to_csv(d / "history.csv", index=False)
    np.save(d / "test_pred.npy", test_pred)
    np.save(d / "test_origins.npy", test_origins)
    (d / "meta.json").write_text(json.dumps(meta, indent=2))

    summary = RESULTS / "all_runs.csv"
    rows = res_rows.assign(run=run)
    if summary.exists():
        old = pd.read_csv(summary)
        rows = pd.concat([old[old.run != run], rows], ignore_index=True)
    rows.to_csv(summary, index=False)


def main():
    args = parse_args()
    if args.lr is None:
        args.lr = MODEL_LR[args.model]
    if args.model == "patchtst" and args.weather:
        raise SystemExit("PatchTST is channel-independent: weather cannot inform the target. Use --weather 0.")
    set_seed(args.seed)
    device = get_device(args.device)
    L = C.CONTEXTS[args.context]
    run = f"{args.model}_ctx{args.context}_{'wx' if args.weather else 'nowx'}_s{args.seed}"
    if not args.revin:
        run += "_norevin"
    if args.lr != MODEL_LR[args.model]:
        run += f"_lr{args.lr:g}"
    if args.max_batches:
        run += "_SMOKE"
    print(f"Run: {run}  |  device: {device}")

    data = build(train_stride=args.train_stride)
    mk = lambda split, shuffle: WindowLoader(data, split, L, bool(args.weather), args.batch,
                                             shuffle, device, args.seed)
    train_loader, val_loader, test_loader = mk("train", True), mk("val", False), mk("test", False)

    model = build_model(args, train_loader.n_features, train_loader.n_calendar, L).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Inputs per step: {train_loader.n_features}  |  parameters: {n_params:,}  |  "
          f"train windows: {len(train_loader.origins):,}  |  batches/epoch: {len(train_loader)}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
    loss_fn = torch.nn.MSELoss()

    y_val = gather(data["y_raw"], data["origins"]["val"], 0, C.HORIZON)
    y_test = gather(data["y_raw"], data["origins"]["test"], 0, C.HORIZON)

    CKPT.mkdir(exist_ok=True)
    ckpt_path = CKPT / f"{run}.pt"
    best, bad, history = float("inf"), 0, []
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total, n, n_batches = time.time(), 0.0, 0, 0
        for bi, (xp, xf, y, _) in enumerate(train_loader):
            if args.max_batches and bi >= args.max_batches:
                break
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xp, xf), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            total += loss.item() * len(y)
            n += len(y)
            n_batches += 1
        train_time = time.time() - t0

        val_mae = mae(y_val, predict(model, val_loader, data["scaler"]))
        sched.step(val_mae)
        lr = opt.param_groups[0]["lr"]
        history.append({"epoch": epoch, "train_mse_scaled": total / n, "val_mae": val_mae,
                        "lr": lr, "epoch_train_sec": train_time})
        improved = val_mae < best
        if improved:
            best, bad = val_mae, 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            bad += 1
        print(f"epoch {epoch:3d} | train MSE(scaled) {total / n:.4f} | val MAE {val_mae:9.1f} | "
              f"lr {lr:.1e} | {train_time:6.1f}s ({train_time / n_batches:.3f}s/batch)"
              f"{'  *best*' if improved else ''}")
        if bad >= args.patience:
            print(f"Early stopping: no val improvement for {args.patience} epochs.")
            break

    total_time = time.time() - t_start
    model.load_state_dict(torch.load(ckpt_path, map_location=device))

    t_inf = time.time()
    test_pred = predict(model, test_loader, data["scaler"])
    inference_sec = time.time() - t_inf
    val_pred = predict(model, val_loader, data["scaler"])

    res = pd.concat([horizon_table(y_val, val_pred, run, "val"),
                     horizon_table(y_test, test_pred, run, "test")], ignore_index=True)
    steps = {"val": per_step_mae(y_val, val_pred), "test": per_step_mae(y_test, test_pred)}
    meta = {**vars(args), "run": run, "device": str(device), "n_params": n_params,
            "best_val_mae": best, "epochs_run": len(history), "train_total_sec": round(total_time, 1),
            "test_inference_sec": round(inference_sec, 2)}
    save_run(run, res, steps, history, test_pred, data["origins"]["test"], meta)

    print("\n" + res.round({"MAE": 1, "RMSE": 1, "sMAPE": 3}).to_string(index=False))
    print(f"\nTotal training time {total_time / 60:.1f} min | saved results/runs/{run}/")


if __name__ == "__main__":
    main()
