"""Per-op test: csrc/kv_write.cu vs slice assignment.

Run from python/:  python ../tests/test_kv_write.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../python"))
from tinyinfer.models.qwen3_custom import TORCH_OPS, build_ops  # noqa: E402

kv_write = build_ops({"kv_write"})["kv_write"]
assert kv_write is not TORCH_OPS["kv_write"], "CUDA kernel did not load"

torch.manual_seed(0)
cache = torch.randn(64, 8, 128, device="cuda").half()
want = cache.clone()
# a prefill, single-token appends, and a write that ends exactly at the last slot
for S, pos in [(17, 0), (1, 17), (1, 18), (3, 61)]:
    new = torch.randn(S, 8, 128, device="cuda").half()
    kv_write(cache, new, pos)
    TORCH_OPS["kv_write"](want, new, pos)
    ok = torch.equal(cache, want)  # also checks that nothing outside the slice changed
    print(f"S={S:2d} pos={pos:2d}  {'ok' if ok else 'FAIL'}")
    assert ok

try:
    kv_write(cache, torch.zeros(2, 8, 128, device="cuda").half(), 63)
except RuntimeError:
    print("overflow rejected  ok")
else:
    raise AssertionError("writing past the end must raise")
print("PASS")
