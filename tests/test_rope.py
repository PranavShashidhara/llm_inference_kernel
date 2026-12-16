"""Per-op test: csrc/rope.cu vs qwen3_ref.apply_rope on random fp16 inputs.

Run from python/:  python ../tests/test_rope.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../python"))
from tinyinfer.models import qwen3_ref  # noqa: E402
from tinyinfer.models.qwen3_custom import build_ops  # noqa: E402

rope = build_ops({"rope"})["rope"]
assert rope is not qwen3_ref.apply_rope, "CUDA kernel did not load"

torch.manual_seed(0)
# (S, heads, head_dim); the positions of the last case are offset, as in decode
for S, heads, D, start in [(1, 16, 128, 0), (7, 8, 128, 0), (333, 16, 128, 0), (3, 1, 6, 0), (1, 8, 128, 4000)]:
    x = (torch.randn(S, heads, D, device="cuda") * 3).half()
    pos = torch.arange(start, start + S, device="cuda")
    cos, sin = qwen3_ref.rope_cos_sin(pos, D, 1e6)
    got, want = rope(x, cos, sin), qwen3_ref.apply_rope(x, cos, sin)
    assert got.shape == want.shape and got.dtype == want.dtype
    err = (got.float() - want.float()).abs().max().item()
    ok = torch.allclose(got.float(), want.float(), rtol=1e-2, atol=1e-2)
    print(f"S={S:4d} heads={heads:2d} D={D:3d} start={start:4d}  max|diff|={err:.3e}  {'ok' if ok else 'FAIL'}")
    assert ok
print("PASS")
