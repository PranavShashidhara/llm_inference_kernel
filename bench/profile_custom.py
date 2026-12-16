"""Time and profile the custom kernels against the PyTorch reference (GPU only).

    python bench/profile_custom.py models/Qwen3-1.7B --profile
    python bench/profile_custom.py models/Qwen3-1.7B --bench-decode 128
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../python"))
from tinyinfer.models.qwen3_custom import Qwen3Custom  # noqa: E402
from tinyinfer.models.qwen3_ref import Qwen3Ref  # noqa: E402
from tinyinfer.ops import TORCH_OPS, build_ops  # noqa: E402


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


@torch.no_grad()
def bench_decode(model, ids: torch.Tensor, n: int, peak_gbps: float = 616.0) -> None:
    """Time n greedy decode steps (plus the short prompt prefill) with CUDA events and report tok/s and the
    effective weight bandwidth. The timed region is wrapped in an NVTX range and cudaProfilerStart/Stop, so
    `nsys profile --capture-range=cudaProfilerApi` captures only it."""
    model.generate(ids, max_new_tokens=8)                     # warmup: JIT, allocator, caches
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.profiler.start()
    torch.cuda.nvtx.range_push("decode")
    start.record()
    model.generate(ids, max_new_tokens=n)
    end.record()
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()
    torch.cuda.profiler.stop()
    ms = start.elapsed_time(end)
    # bytes read per token: every layer weight plus the lm_head (the embedding lookup reads one row)
    nbytes = sum(t.numel() * t.element_size() for k, t in model.w.items() if "model.layers." in k)
    nbytes += model.lm_head.numel() * model.lm_head.element_size()
    gbps = nbytes * n / (ms / 1e3) / 1e9
    print(f"\ndecode: {n} tokens in {ms:.1f} ms = {ms / n:.2f} ms/token, {1e3 * n / ms:.1f} tok/s; "
          f"weights {nbytes / 1e9:.2f} GB/token -> {gbps:.0f} GB/s effective "
          f"({100 * gbps / peak_gbps:.0f}% of {peak_gbps:.0f} GB/s; ceiling {peak_gbps / (nbytes / 1e9):.0f} tok/s)")


def main():
    from transformers import AutoTokenizer  # tokenizer only

    ap = argparse.ArgumentParser(description="Profile custom-kernel Qwen3.")
    ap.add_argument("model_dir")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--use", default=None, help="comma-separated ops to take from kernels (default: all available)")
    ap.add_argument("--gemm-variant", type=int, default=0, choices=[0, 1])
    ap.add_argument("--profile", action="store_true", help="time ref vs custom and print a per-kernel table")
    ap.add_argument("--bench-decode", type=int, default=0, metavar="N", help="time N greedy decode steps")
    ap.add_argument("--seq-len", type=int, default=512, help="tokens per forward when profiling")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=5)
    args = ap.parse_args()

    ops = build_ops(set(args.use.split(",")) if args.use else None)
    if args.gemm_variant and ops["gemm"] is not TORCH_OPS["gemm"]:
        base_gemm = ops["gemm"]
        ops["gemm"] = lambda x, w: base_gemm(x, w, args.gemm_variant)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    ref = Qwen3Ref.from_pretrained(args.model_dir)
    custom = Qwen3Custom(ref.cfg, ref.w, ops)
    if args.bench_decode:
        ids = torch.tensor(tok(args.prompt)["input_ids"], device="cuda")
        bench_decode(custom, ids, args.bench_decode)
    if args.profile:
        pids = torch.randint(0, ref.cfg.vocab_size, (args.seq_len,), device="cuda")
        profile_kernels(ref, custom, pids, args.warmup, args.iters)


if __name__ == "__main__":
    main()
