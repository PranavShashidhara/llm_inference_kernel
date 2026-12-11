"""Example: plugging custom CUDA kernels into the pure-PyTorch Qwen3 reference.

qwen3_ref.py stays untouched. This file shows the integration pattern:

  1. OP_SOURCES / build_ops: map each op name to your own .cu file. Each op starts as the
     PyTorch reference; if its .cu exists it is compiled and replaces the reference. Ops
     without a .cu yet silently use PyTorch, so you can swap one kernel at a time.
  2. Qwen3Custom: subclasses Qwen3Ref and routes its ops through OPS.
  3. compare(): runs ref and custom on the same input, layer by layer, so the first
     diverging layer points at the kernel to debug.

Usage:
    python -m tinyinfer.models.qwen3_custom models/Qwen3-1.7B --use rmsnorm,rope,swiglu
    (run from python/, or with python/ on PYTHONPATH)

To add a kernel:
    a. write csrc/<op>.cu with the kernel, a launcher taking torch tensors, and a
       PYBIND11_MODULE exporting it under the op name (working example: csrc/rmsnorm.cu)
    b. nothing else here needs to change; build_ops compiles it on the next run
    c. add a per-op test comparing it to the matching function in qwen3_ref.py
"""
from __future__ import annotations

import contextlib
import os

import torch
import torch.nn.functional as F

from . import qwen3_ref
from .qwen3_ref import Qwen3Ref

# ---------------------------------------------------------------------------------------
# 1. Op registry
# ---------------------------------------------------------------------------------------

# Reference implementations. Signatures are the contract your kernels must match.
#   rmsnorm(x, weight, eps)  x: [..., D]  (called with [S, D] and [S, heads, head_dim])
#   rope(x, cos, sin)        x: [S, heads, head_dim], cos/sin: [S, head_dim/2] fp32
#   swiglu(gate, up)         silu(gate) * up, both [S, intermediate]
TORCH_OPS = {
    "rmsnorm": qwen3_ref.rmsnorm,
    "rope": qwen3_ref.apply_rope,
    "swiglu": lambda gate, up: F.silu(gate) * up,
    "gemm": lambda x, w: x @ w.T,            # x: [..., K], w: [N, K]
}


# Your own CUDA source for each op. Path is relative to the repo root. An op whose file
# does not exist yet stays on PyTorch. Each file is compiled as its own extension, so a
# broken kernel only affects its own op. Each .cu must define a function with the op's
# name and export it with PYBIND11_MODULE (see csrc/rmsnorm.cu).
OP_SOURCES = {
    "rmsnorm": "csrc/rmsnorm.cu",
    "rope": "csrc/rope.cu",
    "swiglu": "csrc/swiglu.cu",
    "gemm": "csrc/GEMM.cu",
}


def _build_kernel(op: str, src: str):
    """JIT-compile one .cu file with nvcc (needs ninja + nvcc) and return the op function."""
    from torch.utils.cpp_extension import load

    mod = load(name=f"tinyinfer_{op}", sources=[src],
               extra_cuda_cflags=["-O3", "-arch=sm_75"], verbose=False)
    return getattr(mod, op)


def build_ops(use: set[str] | None = None) -> dict:
    """Return {op name: callable}. An op uses your CUDA source if its file in OP_SOURCES
    exists and the op is in `use` (None = all). Prints which backend each op got."""
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
    ops = dict(TORCH_OPS)
    for name, rel in OP_SOURCES.items():
        src = os.path.join(root, rel)
        if os.path.isfile(src) and (use is None or name in use):
            ops[name] = _build_kernel(name, src)
            print(f"  op {name:8s} -> CUDA kernel ({rel})")
        else:
            print(f"  op {name:8s} -> PyTorch reference")
    return ops


# ---------------------------------------------------------------------------------------
# 2. Model that routes through the registry
# ---------------------------------------------------------------------------------------

class Qwen3Custom(Qwen3Ref):
    """Same weights, same math, but rmsnorm / rope / swiglu / gemm come from `ops`.

    qwen3_ref looks up rmsnorm and apply_rope as module globals at call time, so we
    point those names at our ops for the duration of forward() and restore them after.
    The MLP is a method, so it is simply overridden. No need to edit qwen3_ref.py.
    """

    def __init__(self, cfg, weights, ops: dict):
        super().__init__(cfg, weights)
        self.ops = ops

    @contextlib.contextmanager
    def _patched(self):
        saved = (qwen3_ref.rmsnorm, qwen3_ref.apply_rope)
        qwen3_ref.rmsnorm, qwen3_ref.apply_rope = self.ops["rmsnorm"], self.ops["rope"]
        try:
            yield
        finally:
            qwen3_ref.rmsnorm, qwen3_ref.apply_rope = saved

    def forward(self, *args, **kwargs):
        with self._patched():
            return super().forward(*args, **kwargs)

    def _mlp(self, i: int, h: torch.Tensor):
        w, p = self.w, f"model.layers.{i}.mlp."
        gate = self._linear(h, w[p + "gate_proj.weight"])
        up = self._linear(h, w[p + "up_proj.weight"])
        return self._linear(self.ops["swiglu"](gate, up), w[p + "down_proj.weight"])

    def _linear(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return self.ops["gemm"](x, weight)  # csrc/GEMM.cu if built, else x @ w.T

    # Attention (paged KV cache, flash prefill, paged decode) does not fit this "swap one
    # function" pattern: it needs a different cache layout. When you get there, override
    # _attention here and keep the reference's growing-cache version as the oracle.


# ---------------------------------------------------------------------------------------
# 3. Layer-by-layer comparison against the reference
# ---------------------------------------------------------------------------------------

def compare(ref: Qwen3Ref, custom: Qwen3Custom, input_ids: torch.Tensor,
            rel_tol: float = 1e-2) -> bool:
    """Run both models on input_ids and report the first layer whose output diverges.

    Uses relative L2 error ||a-b|| / ||b|| per layer instead of elementwise allclose: in fp16
    a 1-ulp flip on a large activation is normal and grows with depth, so an elementwise
    tolerance fails on noise. A real kernel bug shows up as a large error from the first
    layer that uses it. For a sharper test of one kernel, use tests/test_rmsnorm.py.
    """
    lr, hr = ref.forward(input_ids, return_hidden=True)
    lc, hc = custom.forward(input_ids, return_hidden=True)

    ok = True
    for i, (a, b) in enumerate(zip(hr["layers"], hc["layers"])):
        a, b = a.float(), b.float()
        rel = ((a - b).norm() / a.norm()).item()
        good = rel < rel_tol
        print(f"layer {i:2d}  max|diff|={(a - b).abs().max().item():.3e}  rel L2={rel:.3e}  "
              f"{'ok' if good else 'DIVERGED'}")
        if not good:
            print(f"first divergence at layer {i}: check the kernels used in that layer")
            ok = False
            break

    same_tokens = bool((lr.argmax(-1) == lc.argmax(-1)).all())
    print(f"logits max|diff|={(lr.float() - lc.float()).abs().max().item():.3e}, "
          f"argmax identical: {same_tokens}")
    return ok and same_tokens


def _time_forward(model, ids, label: str, warmup: int, iters: int) -> float:
    """Average ms per forward using CUDA events. The timed loop is also wrapped in NVTX ranges
    and cudaProfilerStart/Stop, so `nsys profile --capture-range=cudaProfilerApi` or
    `ncu --profile-from-start off` capture only this region."""
    with torch.no_grad():
        for _ in range(warmup):  # JIT compile, cuBLAS init, caches
            model.forward(ids)
        torch.cuda.synchronize()

        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.profiler.start()
        start.record()
        for i in range(iters):
            torch.cuda.nvtx.range_push(f"{label}_forward_{i}")
            model.forward(ids)
            torch.cuda.nvtx.range_pop()
        end.record()
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
    return start.elapsed_time(end) / iters


def profile_kernels(ref: Qwen3Ref, custom: Qwen3Custom, ids: torch.Tensor,
                    warmup: int = 3, iters: int = 5) -> None:
    """Compare end-to-end time of ref vs custom, then print a per-kernel table for custom.

    The table lists every CUDA kernel by name (your rmsnorm_kernel, cuBLAS GEMMs, ...) with
    call count and GPU time, so you can confirm your kernel runs and see its share of time.
    For hardware metrics on one kernel (bandwidth, occupancy), wrap this script in ncu."""
    from torch.profiler import ProfilerActivity, profile

    t_ref = _time_forward(ref, ids, "ref", warmup, iters)
    t_cus = _time_forward(custom, ids, "custom", warmup, iters)
    print(f"\nforward, seq_len={ids.numel()}:  ref {t_ref:.2f} ms   custom {t_cus:.2f} ms   "
          f"speedup {t_ref / t_cus:.2f}x")

    with torch.no_grad(), profile(activities=[ProfilerActivity.CUDA]) as prof:
        custom.forward(ids)
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))


def main():
    import argparse

    from transformers import AutoTokenizer  # tokenizer only

    ap = argparse.ArgumentParser(description="Compare custom-kernel Qwen3 against the PyTorch reference.")
    ap.add_argument("model_dir")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--use", default=None, help="comma-separated ops to take from kernels (default: all available)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--profile", action="store_true",
                    help="after the correctness check, time ref vs custom and print a per-kernel table")
    ap.add_argument("--seq-len", type=int, default=512, help="tokens per forward when profiling")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=5)
    args = ap.parse_args()

    use = set(args.use.split(",")) if args.use else None
    print("op backends:")
    ops = build_ops(use)

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    ref = Qwen3Ref.from_pretrained(args.model_dir, device=args.device)
    custom = Qwen3Custom(ref.cfg, ref.w, ops)  # shares weights, no second copy on the GPU
    ids = torch.tensor(tok(args.prompt)["input_ids"], device=args.device)

    ok = compare(ref, custom, ids)
    print("PASS" if ok else "FAIL")
    if args.profile:
        # Random ids: only the shape matters for timing.
        pids = torch.randint(0, ref.cfg.vocab_size, (args.seq_len,), device=args.device)
        profile_kernels(ref, custom, pids, args.warmup, args.iters)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()

