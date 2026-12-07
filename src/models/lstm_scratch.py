"""
Model 2 — LSTM implemented from scratch (no nn.LSTM / nn.LSTMCell).

Gate equations for one time step (x_t input, h_{t-1} hidden, c_{t-1} cell):
    i_t = sigmoid(x_t W_xi + h_{t-1} W_hi + b_i)     input gate
    f_t = sigmoid(x_t W_xf + h_{t-1} W_hf + b_f)     forget gate
    g_t = tanh   (x_t W_xg + h_{t-1} W_hg + b_g)     candidate cell content
    o_t = sigmoid(x_t W_xo + h_{t-1} W_ho + b_o)     output gate
    c_t = f_t * c_{t-1} + i_t * g_t                  new cell state
    h_t = o_t * tanh(c_t)                            new hidden state

Implementation choices:
- The four gates are stored as ONE matrix (columns ordered i, f, g, o, same order as PyTorch),
  so a single matmul computes all gates. This is a standard efficiency trick, not a shortcut.
- The input part x_t W_x does not depend on h, so it is computed for ALL time steps at once
  before the loop. Only h_{t-1} W_h stays inside the sequential loop.
- Forget-gate bias initialised to 1 (Jozefowicz et al., 2015) so the cell remembers by default.
"""

import math

import torch
import torch.nn as nn


class ScratchLSTMLayer(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.W_x = nn.Parameter(torch.empty(input_size, 4 * hidden_size))
        self.W_h = nn.Parameter(torch.empty(hidden_size, 4 * hidden_size))
        self.b = nn.Parameter(torch.zeros(4 * hidden_size))
        self.reset_parameters()

    def reset_parameters(self):
        k = 1.0 / math.sqrt(self.hidden_size)              # same range as PyTorch's default
        nn.init.uniform_(self.W_x, -k, k)
        nn.init.uniform_(self.W_h, -k, k)
        with torch.no_grad():
            self.b.zero_()
            self.b[self.hidden_size: 2 * self.hidden_size] = 1.0   # forget gate

    def forward(self, x: torch.Tensor, state=None, return_sequence: bool = True):
        """x: (batch, time, input_size). Returns (outputs or None, (h_T, c_T))."""
        B, T, _ = x.shape
        H = self.hidden_size
        if state is None:
            h, c = x.new_zeros(B, H), x.new_zeros(B, H)
        else:
            h, c = state

        x_proj = x @ self.W_x + self.b                     # (B, T, 4H) — one matmul for all steps
        outputs = []
        for t in range(T):
            gates = x_proj[:, t] + h @ self.W_h            # (B, 4H)
            i, f, g, o = gates.chunk(4, dim=1)
            i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
            g = torch.tanh(g)
            c = f * c + i * g
            h = o * torch.tanh(c)
            if return_sequence:
                outputs.append(h)
        out = torch.stack(outputs, dim=1) if return_sequence else None
        return out, (h, c)


class LSTMForecaster(nn.Module):
    """
    Encoder + direct multi-output head, reading the past in HOURLY TOKENS:

        past window (B, L, F)
          -> reshape to (B, L/p, p*F): each recurrent step consumes p = 6 consecutive
             10-minute steps (one hour), all values kept -> lossless, no averaging
          -> stacked scratch LSTM -> h_T (B, hidden) -> MLP -> (B, 144)

    Why tokens of one hour (measured in Phase 4, see benchmark):
      - 7-day context = 168 recurrent steps instead of 1,008 -> about 6x less sequential work;
      - a 6x shorter backpropagation-through-time path, which eases vanishing gradients.
    patch = 1 recovers the plain step-by-step LSTM.
    All 144 future steps are predicted at once (no recursive feeding of predictions).
    """

    def __init__(self, n_features: int, hidden: int = 128, layers: int = 1,
                 dropout: float = 0.1, horizon: int = 144, patch: int = 6):
        super().__init__()
        self.patch = patch
        in_size = n_features * patch
        self.layers = nn.ModuleList(
            [ScratchLSTMLayer(in_size if i == 0 else hidden, hidden) for i in range(layers)]
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, horizon))

    def forward(self, x_past: torch.Tensor, x_future_cal: torch.Tensor = None) -> torch.Tensor:
        # x_future_cal is accepted for a common interface with TFT; the LSTM does not use it.
        B, L, F = x_past.shape
        assert L % self.patch == 0, "context length must be a multiple of the patch size"
        h_in = x_past.reshape(B, L // self.patch, self.patch * F)   # consecutive steps grouped
        for i, layer in enumerate(self.layers):
            is_last = i == len(self.layers) - 1
            seq, (h_T, _) = layer(h_in, return_sequence=not is_last)
            if not is_last:
                h_in = self.dropout(seq)
        return self.head(self.dropout(h_T))
