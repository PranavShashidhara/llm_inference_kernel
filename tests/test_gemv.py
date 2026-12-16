"""Per-op test: csrc/gemv.cu vs x @ w.T, plus timing.

Run from python/:  python ../tests/test_gemv.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../python"))
from tinyinfer.models.qwen3_custom import TORCH_OPS, build_ops  # noqa: E402

gemv = build_ops({"gemv"})["gemv"]
assert gemv is not TORCH_OPS["gemv"], "CUDA kernel did not load"

torch.manual_seed(0)
# (x shape, N): 1-D and [1, K], N not a multiple of 8 warps, K not a multiple of 256
for shape, N in [((1, 2048), 2048), ((2048,), 6144), ((1, 6144), 2048), ((1, 1000), 13), ((1, 2048), 151936)]:
    K = shape[-1]
    x = torch.randn(*shape, device="cuda").half()
    w = (torch.randn(N, K, device="cuda") * K ** -0.5).half()
    got, want = gemv(x, w), x @ w.T
    assert got.shape == want.shape and got.dtype == want.dtype
    err = (got.float() - want.float()).abs().max().item()
    ok = torch.allclose(got.float(), want.float(), rtol=1e-2, atol=1e-2)
    print(f"K={K:5d} N={N:6d} max|diff|={err:.3e}  {'ok' if ok else 'FAIL'}")
    assert ok

def bench(f, it=100):
    for _ in range(10): f()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(it): f()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / it

for N, K in [(6144, 2048), (151936, 2048)]:
    x = torch.randn(1, K, device="cuda").half()
    w = torch.randn(N, K, device="cuda").half()
    for name, f in [("custom", lambda: gemv(x, w)), ("torch", lambda: x @ w.T)]:
        ms = bench(f)
        print(f"N={N:6d} K={K} {name:6s} {ms * 1000:8.1f} us  {N * K * 2 / ms / 1e6:6.1f} GB/s of weights")
print("PASS")
