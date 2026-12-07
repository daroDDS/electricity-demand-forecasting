"""
Model 3 — PatchTST (Nie et al., "A Time Series is Worth 64 Words", ICLR 2023).

Pipeline for one series (the target), after RevIN (applied by the shared wrapper):

    x (B, L)
      -> pad the end with S copies of the last value (as in the paper)
      -> unfold into N overlapping patches of length P, stride S       (B, N, P)
      -> linear patch embedding + learnable positional embedding        (B, N, d)
      -> Transformer encoder (self-attention between patches)           (B, N, d)
      -> flatten + linear head                                          (B, 144)

Our settings: P = 12 (2 h), S = 6 (1 h)  ->  N = 24 patches for 24 h context, 168 for 7 days.
The stride of 1 h matches the LSTM's hourly tokens, so both models "see" the past at the
same granularity; the 2-h patch length gives each token overlap with its neighbours.

Channel independence: PatchTST processes each channel separately with shared weights and never
mixes channels. Weather channels therefore cannot inform the demand forecast, so we run
PatchTST univariate (target only). This is a property of the architecture, reported as such.

Encoder layers use PyTorch's nn.TransformerEncoderLayer (standard building block; the
"from scratch" requirement applies to the LSTM). LayerNorm is used instead of the paper's
BatchNorm for simplicity.
"""

import torch
import torch.nn as nn


class PatchTST(nn.Module):
    def __init__(self, context: int, horizon: int = 144, patch_len: int = 12, stride: int = 6,
                 d_model: int = 128, n_heads: int = 16, n_layers: int = 3, d_ff: int = 256,
                 dropout: float = 0.2):
        super().__init__()
        self.patch_len, self.stride = patch_len, stride
        self.n_patches = (context - patch_len) // stride + 2          # +1 from end padding
        self.embed = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.empty(1, self.n_patches, d_model).uniform_(-0.02, 0.02))
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout,
                                           activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Linear(self.n_patches * d_model, horizon)

    def forward(self, x_past: torch.Tensor, x_future_cal: torch.Tensor = None) -> torch.Tensor:
        x = x_past[..., 0]                                            # target channel only
        x = torch.cat([x, x[:, -1:].expand(-1, self.stride)], dim=1)  # end padding
        patches = x.unfold(1, self.patch_len, self.stride)            # (B, N, P)
        z = self.drop(self.embed(patches) + self.pos)                 # (B, N, d)
        z = self.encoder(z)                                           # attention across patches
        return self.head(z.flatten(1))                                # (B, 144)
