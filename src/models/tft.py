"""
Model 4 — Temporal Fusion Transformer, compact implementation
(Lim, Arik, Loeff & Pfister, "Temporal Fusion Transformers for interpretable multi-horizon
time series forecasting", International Journal of Forecasting, 2021).

Inputs, split by WHAT IS KNOWN WHEN (the core idea of TFT):
    past observed inputs  x_past (B, L, F): target (+ past weather if enabled) + calendar
    known future inputs   x_fut  (B, H, 5): calendar only (hour, day of week, Ramadan)
    Future weather is never given (it is not known in a real forecast).

Components kept from the paper:
    1. Gated Residual Network (GRN) with GLU gating  -> lets the model switch blocks off
    2. Variable Selection Networks (past and future) -> learned, interpretable feature weights
    3. LSTM encoder (past) + LSTM decoder (future)   -> local temporal processing
    4. Gate + Add & Norm after every block
    5. Interpretable multi-head attention: heads share V, attention averaged across heads,
       causal mask (a future step only attends to the past and earlier future steps)
    6. Position-wise GRN + linear output head

Simplifications (documented in the report):
    - No static covariates (we forecast a single series), so no static encoders/enrichment context.
    - Point forecast trained with MSE (same loss as all models), not quantile outputs.
    - Hourly tokens: each variable enters as its 6 ten-minute values of one hour (same
      granularity as our LSTM and PatchTST). Each future hour token outputs its 6 steps.
    - Encoder/decoder use nn.LSTM (the from-scratch requirement applies to Model 2).

After every forward pass, the latest weights are kept for interpretability:
    self.past_var_weights (B, Tp, F)   self.future_var_weights (B, Tf, 5)
    self.attn_weights     (B, Tf, Tp+Tf)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GLU(nn.Module):
    """Gated linear unit: sigmoid(W1 x) * (W2 x). Output near 0 = block suppressed."""

    def __init__(self, d_in, d_out):
        super().__init__()
        self.lin = nn.Linear(d_in, 2 * d_out)

    def forward(self, x):
        a, b = self.lin(x).chunk(2, dim=-1)
        return torch.sigmoid(a) * b


class GateAddNorm(nn.Module):
    def __init__(self, d, dropout):
        super().__init__()
        self.drop, self.glu, self.norm = nn.Dropout(dropout), GLU(d, d), nn.LayerNorm(d)

    def forward(self, x, skip):
        return self.norm(skip + self.glu(self.drop(x)))


class GRN(nn.Module):
    """GRN(a) = LayerNorm(skip(a) + GLU(W1 ELU(W2 a)))."""

    def __init__(self, d_in, d_hidden, d_out, dropout):
        super().__init__()
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.fc1, self.fc2 = nn.Linear(d_in, d_hidden), nn.Linear(d_hidden, d_out)
        self.drop, self.glu, self.norm = nn.Dropout(dropout), GLU(d_out, d_out), nn.LayerNorm(d_out)

    def forward(self, a):
        h = self.fc2(F.elu(self.fc1(a)))
        return self.norm(self.skip(a) + self.glu(self.drop(h)))


class VariableSelection(nn.Module):
    """
    Each variable v (its p values in a token) -> own embedding e_v (d)
    weights w = softmax(GRN(concat of all e_v))           (one weight per variable)
    output   = sum_v w_v * GRN_v(e_v)
    """

    def __init__(self, n_vars, patch, d, dropout):
        super().__init__()
        self.n_vars = n_vars
        self.embed_w = nn.Parameter(torch.randn(n_vars, patch, d) * patch ** -0.5)
        self.embed_b = nn.Parameter(torch.zeros(n_vars, d))
        self.selector = GRN(n_vars * d, d, n_vars, dropout)
        self.var_grns = nn.ModuleList([GRN(d, d, d, dropout) for _ in range(n_vars)])

    def forward(self, x):                                   # x: (B, T, n_vars, patch)
        e = torch.einsum("btvp,vpd->btvd", x, self.embed_w) + self.embed_b
        w = torch.softmax(self.selector(e.flatten(2)), dim=-1)              # (B, T, V)
        h = torch.stack([g(e[:, :, i]) for i, g in enumerate(self.var_grns)], dim=2)
        return (w.unsqueeze(-1) * h).sum(dim=2), w


class InterpretableAttention(nn.Module):
    """Multi-head attention with a value projection SHARED by all heads, heads averaged."""

    def __init__(self, d, n_heads, dropout):
        super().__init__()
        self.h, self.dk = n_heads, d // n_heads
        self.q, self.k = nn.Linear(d, d), nn.Linear(d, d)
        self.v, self.out = nn.Linear(d, self.dk), nn.Linear(self.dk, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, query, keys, mask):                  # query (B,Tf,d), keys (B,T,d)
        B, Tf, _ = query.shape
        T = keys.shape[1]
        q = self.q(query).view(B, Tf, self.h, self.dk).transpose(1, 2)    # (B,h,Tf,dk)
        k = self.k(keys).view(B, T, self.h, self.dk).transpose(1, 2)      # (B,h,T,dk)
        scores = q @ k.transpose(-1, -2) / self.dk ** 0.5                 # (B,h,Tf,T)
        scores = scores.masked_fill(~mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1).mean(dim=1)                  # (B,Tf,T) averaged
        return self.out(self.drop(attn) @ self.v(keys)), attn


class TFT(nn.Module):
    def __init__(self, n_past: int, n_future: int, context: int, horizon: int = 144,
                 patch: int = 6, d: int = 64, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert context % patch == 0 and horizon % patch == 0
        self.patch, self.Tp, self.Tf = patch, context // patch, horizon // patch
        self.vsn_past = VariableSelection(n_past, patch, d, dropout)
        self.vsn_future = VariableSelection(n_future, patch, d, dropout)
        self.encoder = nn.LSTM(d, d, batch_first=True)
        self.decoder = nn.LSTM(d, d, batch_first=True)
        self.lstm_gate = GateAddNorm(d, dropout)
        self.enrich = GRN(d, d, d, dropout)
        self.attention = InterpretableAttention(d, n_heads, dropout)
        self.attn_gate = GateAddNorm(d, dropout)
        self.pos_grn = GRN(d, d, d, dropout)
        self.out_gate = GateAddNorm(d, dropout)
        self.head = nn.Linear(d, patch)
        T = self.Tp + self.Tf
        q_pos = torch.arange(self.Tp, T)[:, None]
        self.register_buffer("mask", torch.arange(T)[None, :] <= q_pos, persistent=False)

    def _tokens(self, x):                                   # (B, L, V) -> (B, L/p, V, p)
        B, L, V = x.shape
        return x.reshape(B, L // self.patch, self.patch, V).transpose(2, 3)

    def forward(self, x_past: torch.Tensor, x_future_cal: torch.Tensor) -> torch.Tensor:
        xp, wp = self.vsn_past(self._tokens(x_past))           # (B, Tp, d)
        xf, wf = self.vsn_future(self._tokens(x_future_cal))   # (B, Tf, d)

        enc, state = self.encoder(xp)
        dec, _ = self.decoder(xf, state)                       # decoder starts from encoder state
        lstm_out = self.lstm_gate(torch.cat([enc, dec], 1), torch.cat([xp, xf], 1))

        enriched = self.enrich(lstm_out)
        query = enriched[:, self.Tp:]                          # only future tokens are predicted
        att, attn = self.attention(query, enriched, self.mask)
        x = self.attn_gate(att, query)
        x = self.out_gate(self.pos_grn(x), lstm_out[:, self.Tp:])

        self.past_var_weights, self.future_var_weights = wp.detach(), wf.detach()
        self.attn_weights = attn.detach()
        return self.head(x).flatten(1)                         # (B, Tf * patch) = (B, 144)
