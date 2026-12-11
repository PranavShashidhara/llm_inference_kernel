"""Per-op test: csrc/rmsnorm.cu vs qwen3_ref.rmsnorm on random fp16 inputs.

Run from python/:  python ../tests/test_rmsnorm.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../python"))
from tinyinfer.models import qwen3_ref  # noqa: E402
from tinyinfer.models.qwen3_custom import build_ops  # noqa: E402

ops = build_ops({"rmsnorm"})
rmsnorm = ops["rmsnorm"]
assert rmsnorm is not qwen3_ref.rmsnorm, "CUDA kernel did not load"

torch.manual_seed(0)
cases = [(1, 2048), (7, 2048), (128, 2048), (5, 16, 128), (1, 3, 1000)]  # last: D not multiple of 256
worst = 0.0
for shape in cases:
    x = (torch.randn(*shape, device="cuda") * 3).half()
    w = torch.randn(shape[-1], device="cuda").half()
    got, want = rmsnorm(x, w, 1e-6), qwen3_ref.rmsnorm(x, w, 1e-6)
    assert got.shape == want.shape and got.dtype == want.dtype
    err = (got.float() - want.float()).abs().max().item()
    worst = max(worst, err)
    ok = torch.allclose(got.float(), want.float(), rtol=1e-2, atol=1e-2)
    print(f"{str(shape):16s} max|diff|={err:.3e}  {'ok' if ok else 'FAIL'}")
    assert ok
print(f"PASS (worst max|diff|={worst:.3e})")
