"""Per-op test: csrc/argmax.cu vs torch.argmax.

Run from python/:  python ../tests/test_argmax.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../python"))
from tinyinfer.models.qwen3_custom import TORCH_OPS, build_ops  # noqa: E402

argmax = build_ops({"argmax"})["argmax"]
assert argmax is not TORCH_OPS["argmax"], "CUDA kernel did not load"

def check(name, x):
    got, want = argmax(x), x.argmax(-1)
    ok = got.shape == want.shape and got.dtype == want.dtype and bool((got == want).all())
    print(f"{name:24s} {str(tuple(x.shape)):12s} {'ok' if ok else 'FAIL'}")
    assert ok, (got, want)

torch.manual_seed(0)
for shape in [(151936,), (4, 151936), (3, 5, 1001), (2, 1)]:
    check("random", torch.randn(*shape, device="cuda").half())
check("all negative", -torch.rand(2, 5000, device="cuda").half() - 1)
x = torch.zeros(10000, device="cuda").half()
x[[7, 4097, 9999]] = 3
check("tie -> first index", x)
x = torch.full((300,), -0.0, device="cuda").half()
x[200] = 0.0
check("-0 ties with +0", x)
x = torch.randn(9000, device="cuda").half()
x[8500] = float("inf")
check("inf", x)
print("PASS")
