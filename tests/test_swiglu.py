"""Per-op test: csrc/swiglu.cu vs silu(gate) * up on random fp16 inputs.

Run from python/:  python ../tests/test_swiglu.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../python"))
from tinyinfer.models.qwen3_custom import TORCH_OPS, build_ops  # noqa: E402

swiglu = build_ops({"swiglu"})["swiglu"]
assert swiglu is not TORCH_OPS["swiglu"], "CUDA kernel did not load"

torch.manual_seed(0)
for shape in [(1, 6144), (7, 6144), (128, 6144), (5, 1001)]:  # last: not a multiple of 256
    gate = (torch.randn(*shape, device="cuda") * 3).half()
    up = (torch.randn(*shape, device="cuda") * 3).half()
    got, want = swiglu(gate, up), TORCH_OPS["swiglu"](gate, up)
    assert got.shape == want.shape and got.dtype == want.dtype
    err = (got.float() - want.float()).abs().max().item()
    ok = torch.allclose(got.float(), want.float(), rtol=1e-2, atol=1e-2)
    print(f"{str(shape):12s} max|diff|={err:.3e}  {'ok' if ok else 'FAIL'}")
    assert ok
print("PASS")
