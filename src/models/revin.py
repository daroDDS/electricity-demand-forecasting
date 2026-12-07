"""
Reversible Instance Normalisation (RevIN; Kim et al., ICLR 2022), applied to the target channel.

Problem it solves: distribution shift. Our test period (Nov-Dec) has a lower demand level than
training, so globally-scaled inputs fall outside what the model saw. RevIN normalises each
input window by ITS OWN mean and std, lets the model predict in that normalised space,
then adds the window's level back. The model learns the SHAPE of demand; the level comes
from the most recent observations.

Leakage check: mean/std are computed from the PAST window only (never the target).
Applied identically to every deep model, so the comparison stays fair.
(Non-learnable variant: no affine parameters.)
"""

import torch
import torch.nn as nn


class RevIN(nn.Module):
    def __init__(self, model: nn.Module, eps: float = 1e-5):
        super().__init__()
        self.model, self.eps = model, eps

    def forward(self, x_past: torch.Tensor, x_future_cal: torch.Tensor = None) -> torch.Tensor:
        y = x_past[..., :1]                                   # channel 0 = target
        mu = y.mean(dim=1, keepdim=True)                      # (B, 1, 1)
        sd = y.std(dim=1, keepdim=True) + self.eps
        x = torch.cat([(y - mu) / sd, x_past[..., 1:]], dim=-1)
        out = self.model(x, x_future_cal)                     # (B, H), normalised space
        return out * sd[:, :, 0] + mu[:, :, 0]                # back to global scale
