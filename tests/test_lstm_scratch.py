"""
Correctness test for the from-scratch LSTM.

Idea: copy our weights into PyTorch's official nn.LSTM. If our gate equations are right,
both must give the same outputs AND the same gradients (to float precision).
This is the strongest evidence you can show that "from scratch" is also "correct".

Run from the project root:
    python -m tests.test_lstm_scratch
"""

import time

import torch
import torch.nn as nn

from src.models.lstm_scratch import ScratchLSTMLayer


def equivalence_test():
    torch.manual_seed(0)
    B, T, I, H = 8, 60, 10, 32
    ours = ScratchLSTMLayer(I, H)
    ref = nn.LSTM(I, H, batch_first=True)
    with torch.no_grad():                         # PyTorch stores (4H, in); we store (in, 4H)
        ref.weight_ih_l0.copy_(ours.W_x.T)
        ref.weight_hh_l0.copy_(ours.W_h.T)
        ref.bias_ih_l0.copy_(ours.b)
        ref.bias_hh_l0.zero_()                    # PyTorch has two biases; ours is their sum

    x1 = torch.randn(B, T, I, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    out1, (h1, c1) = ours(x1)
    out2, (h2, c2) = ref(x2)

    print(f"max |output difference|      = {(out1 - out2).abs().max():.2e}")
    print(f"max |final cell difference|  = {(c1 - c2[0]).abs().max():.2e}")
    assert torch.allclose(out1, out2, atol=1e-5)
    assert torch.allclose(c1, c2[0], atol=1e-5)

    (out1 ** 2).sum().backward()
    (out2 ** 2).sum().backward()
    gx = (x1.grad - x2.grad).abs().max()
    gw = (ours.W_h.grad - ref.weight_hh_l0.grad.T).abs().max()
    print(f"max |input-gradient diff|    = {gx:.2e}")
    print(f"max |W_h-gradient diff|      = {gw:.2e}")
    assert gx < 1e-4 and gw < 1e-4
    print("PASSED: scratch LSTM matches nn.LSTM in forward pass and gradients.\n")


def benchmark(device: str, T: int, B: int = 256, I: int = 10, H: int = 128, reps: int = 2):
    """Time one forward+backward pass: scratch vs nn.LSTM (nn.LSTM uses fused optimised kernels)."""
    dev = torch.device(device)
    x = torch.randn(B, T, I, device=dev)
    for name, layer in [("scratch", ScratchLSTMLayer(I, H)), ("nn.LSTM", nn.LSTM(I, H, batch_first=True))]:
        layer = layer.to(dev)
        times = []
        for _ in range(reps + 1):                # first rep = warm-up, discarded
            t0 = time.time()
            out = layer(x)[0]
            out[:, -1].sum().backward()
            if device == "mps":
                torch.mps.synchronize()
            times.append(time.time() - t0)
        print(f"   {device:>3} | T={T:4d} | {name:8s} | {sum(times[1:]) / reps:.3f} s per batch")


if __name__ == "__main__":
    equivalence_test()
    print("Benchmark (batch 256, hidden 128): one forward+backward pass")
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    for dev in devices:
        for T in (144, 1008):
            benchmark(dev, T)
