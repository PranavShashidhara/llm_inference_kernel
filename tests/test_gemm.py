"""Per-op test + benchmark: csrc/GEMM.cu (tensor-core) vs torch (cuBLAS).

Run from python/:  python ../tests/test_gemm.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../python"))
from tinyinfer.models.qwen3_custom import build_ops  # noqa: E402

gemm = build_ops({"gemm"})["gemm"]

torch.manual_seed(0)
# (M, K, N): ragged M, N/K not multiples of the tile, and a non-%8 shape for the fallback
for M, K, N in [(1, 2048, 2048), (7, 2048, 6144), (128, 2048, 2048), (333, 1000, 520), (300, 2048, 151936 // 8), (50, 77, 33)]:
    x = torch.randn(M, K, device="cuda").half()
    w = (torch.randn(N, K, device="cuda") * K ** -0.5).half()
    want = x @ w.T
    for variant in (0, 1):                      # 0 = WMMA gemm_tc, 1 = ldmatrix + mma.sync gemm_tc2
        got = gemm(x, w, variant)
        err = (got.float() - want.float()).abs().max().item()
        assert torch.allclose(got.float(), want.float(), rtol=1e-2, atol=1e-2), (variant, M, K, N, err)
        print(f"M={M:5d} K={K:5d} N={N:6d} variant {variant} max|diff|={err:.3e} ok")

def bench(f, it=50):
    for _ in range(5): f()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(it): f()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / it

for M, K, N in [(512, 2048, 6144), (2048, 2048, 6144), (4096, 4096, 4096)]:
    x = torch.randn(M, K, device="cuda").half(); w = torch.randn(N, K, device="cuda").half()
    fl = 2 * M * N * K
    for name, f in [("WMMA v0", lambda: gemm(x, w, 0)), ("mma v1", lambda: gemm(x, w, 1)), ("cuBLAS", lambda: x @ w.T)]:
        ms = bench(f)
        print(f"{M}x{K}x{N} {name:8s} {ms:7.3f} ms  {fl / ms / 1e9:6.1f} TFLOPS")
print("PASS")
