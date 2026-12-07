"""
Fast batch iterator over forecast origins (shared by all deep models).

Instead of a per-sample Dataset (slow: one Python call per window), each batch is gathered
with a single fancy-indexing operation on the full series tensor.

Each batch yields:
    x_past       (B, L, F)  past inputs: [scaled target, calendar(5), weather(4) if enabled]
    x_future_cal (B, H, 5)  calendar features of the 144 target steps (known in advance)
    y_future     (B, H)     scaled target
    origins      (B,)       integer positions, for traceability
Weather is NEVER included for future steps (no future-weather leakage).
"""

import math

import numpy as np
import torch

from src import config as C


class WindowLoader:
    def __init__(self, data: dict, split: str, context: int, use_weather: bool,
                 batch_size: int, shuffle: bool, device, seed: int = C.SEED):
        parts = [data["y"][:, None], data["calendar"]]
        if use_weather:
            parts.append(data["weather"])
        self.past = torch.tensor(np.concatenate(parts, axis=1))
        self.cal = torch.tensor(data["calendar"])
        self.y = torch.tensor(data["y"])
        self.origins = data["origins"][split]
        self.context, self.batch_size = context, batch_size
        self.shuffle, self.device = shuffle, device
        self.rng = np.random.default_rng(seed)
        self.past_offsets = torch.arange(-context, 0)
        self.future_offsets = torch.arange(C.HORIZON)

    @property
    def n_features(self) -> int:
        return self.past.shape[1]

    @property
    def n_calendar(self) -> int:
        return self.cal.shape[1]

    def __len__(self):
        return math.ceil(len(self.origins) / self.batch_size)

    def __iter__(self):
        order = self.rng.permutation(len(self.origins)) if self.shuffle else np.arange(len(self.origins))
        for b in range(len(self)):
            o = torch.from_numpy(self.origins[order[b * self.batch_size:(b + 1) * self.batch_size]])
            p_idx = o[:, None] + self.past_offsets
            f_idx = o[:, None] + self.future_offsets
            yield (self.past[p_idx].to(self.device), self.cal[f_idx].to(self.device),
                   self.y[f_idx].to(self.device), o)
