"""Example: plugging custom CUDA kernels into the pure-PyTorch Qwen3 reference.

qwen3_ref.py stays pure PyTorch. This file shows the integration pattern:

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
#   gemm(x, w), gemv(x, w)   x @ w.T; gemv is used when x is a single row
#   argmax(logits)           index of the largest value along the last dim
#   kv_write(cache, new, pos)  cache[pos:pos+len(new)] = new, in place
#   attention(q, k, v)       q [S, H, D], k/v [T, KVH, D] (T >= S, causal, GQA) -> [S, H, D]
def attention_ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mode: int = 0) -> torch.Tensor:
    """PyTorch attention with the same math as Qwen3Ref._attention (fp32 scores/softmax, fp16 P @ V).
    `mode` is ignored; it only mirrors the CUDA op's signature."""
    S, H, D = q.shape
    T, KVH, _ = k.shape
    g = H // KVH
    k = k.repeat_interleave(g, dim=1)
    v = v.repeat_interleave(g, dim=1)
    scores = torch.einsum("shd,thd->hst", q.float(), k.float()) / (D ** 0.5)
    qpos = torch.arange(T - S, T, device=q.device)[:, None]
    kpos = torch.arange(T, device=q.device)[None, :]
    scores = scores.masked_fill(kpos > qpos, float("-inf"))
    probs = torch.softmax(scores, dim=-1).to(v.dtype)
    return torch.einsum("hst,thd->shd", probs, v)


TORCH_OPS = {
    "rmsnorm": qwen3_ref.rmsnorm,
    "rope": qwen3_ref.apply_rope,
    "swiglu": lambda gate, up: F.silu(gate) * up,
    "gemm": lambda x, w: x @ w.T,            # x: [..., K], w: [N, K]
    "gemv": lambda x, w: x @ w.T,            # same, but x holds a single row (decode)
    "argmax": lambda x: x.argmax(-1),        # x: [..., V] -> [...] int64
    "kv_write": lambda cache, new, pos: cache[pos:pos + new.shape[0]].copy_(new),  # in place
    "attention": attention_ref,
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
    "gemv": "csrc/gemv.cu",
    "argmax": "csrc/argmax.cu",
    "kv_write": "csrc/kv_write.cu",
    "attention": "csrc/attention.cu",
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
    """Same weights, same math, but the ops listed in TORCH_OPS come from `ops`, and the
    KV cache is preallocated (max_len tokens) instead of grown with torch.cat.

    qwen3_ref looks up rmsnorm and apply_rope as module globals at call time, so we
    point those names at our ops for the duration of forward() and restore them after.
    The MLP, projections, cache update and sampling are methods, so they are overridden.
    """

    def __init__(self, cfg, weights, ops: dict, max_len: int = 4096):
        super().__init__(cfg, weights)
        self.ops = ops
        self.max_len = min(max_len, cfg.max_position_embeddings)
        self._rope = None   # (cos, sin) for the current forward; positions are the same in every layer

    @contextlib.contextmanager
    def _patched(self):
        saved = (qwen3_ref.rmsnorm, qwen3_ref.apply_rope)
        qwen3_ref.rmsnorm, qwen3_ref.apply_rope = self.ops["rmsnorm"], self.ops["rope"]
        try:
            yield
        finally:
            qwen3_ref.rmsnorm, qwen3_ref.apply_rope = saved

    def forward(self, *args, **kwargs):
        self._rope = None   # the cos/sin tables depend only on positions: build them once per forward, not per layer
        with self._patched():
            return super().forward(*args, **kwargs)

    def _mlp(self, i: int, h: torch.Tensor):
        w, p = self.w, f"model.layers.{i}.mlp."
        gate = self._linear(h, w[p + "gate_proj.weight"])
        up = self._linear(h, w[p + "up_proj.weight"])
        return self._linear(self.ops["swiglu"](gate, up), w[p + "down_proj.weight"])

    def _linear(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        single_row = x.numel() == x.shape[-1]  # decode: one token
        return self.ops["gemv" if single_row else "gemm"](x, weight)

    def _update_cache(self, i: int, k: torch.Tensor, v: torch.Tensor, cache: dict):
        """Preallocated KV cache. cache[i] holds views of the filled part, so its length
        still tells forward() the next position. The full buffers live in the same dict,
        so two generations never share them."""
        past = cache[i][0].shape[0] if i in cache else 0
        end = past + k.shape[0]
        if end > self.max_len:
            raise ValueError(f"KV cache full: need {end} tokens, max_len is {self.max_len}")
        if ("buf", i) not in cache:
            cache["buf", i] = tuple(t.new_empty((self.max_len, *t.shape[1:])) for t in (k, v))
        kbuf, vbuf = cache["buf", i]
        self.ops["kv_write"](kbuf, k, past)
        self.ops["kv_write"](vbuf, v, past)
        cache[i] = (kbuf[:end], vbuf[:end])
        return cache[i]

    def _sample(self, logits: torch.Tensor) -> int:
        return int(self.ops["argmax"](logits))

    def _attention(self, i: int, h: torch.Tensor, positions: torch.Tensor, cache: dict | None):
        """Same as Qwen3Ref._attention up to the cache update; the GQA/mask/softmax/PV block is the
        `attention` op (S == 1 -> decode kernel, S > 1 -> prefill kernel). Keeps the reference's
        _attention as the oracle."""
        c, w = self.cfg, self.w
        p = f"model.layers.{i}.self_attn."
        S = h.shape[0]
        q = self._linear(h, w[p + "q_proj.weight"]).view(S, c.num_attention_heads, c.head_dim)
        k = self._linear(h, w[p + "k_proj.weight"]).view(S, c.num_key_value_heads, c.head_dim)
        v = self._linear(h, w[p + "v_proj.weight"]).view(S, c.num_key_value_heads, c.head_dim)
        q = self.ops["rmsnorm"](q, w[p + "q_norm.weight"], c.rms_norm_eps)
        k = self.ops["rmsnorm"](k, w[p + "k_norm.weight"], c.rms_norm_eps)
        if self._rope is None:
            self._rope = qwen3_ref.rope_cos_sin(positions, c.head_dim, c.rope_theta)
        cos, sin = self._rope
        q, k = self.ops["rope"](q, cos, sin), self.ops["rope"](k, cos, sin)
        if cache is not None:
            k, v = self._update_cache(i, k, v, cache)
        out = self.ops["attention"](q, k, v).reshape(S, c.num_attention_heads * c.head_dim)
        return self._linear(out, w[p + "o_proj.weight"])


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


@torch.no_grad()
def _decode_logits(model, ids: torch.Tensor, forced: list[int]) -> torch.Tensor:
    """Logits for the token after `ids + forced`, computed the way generation does: prefill `ids`,
    then feed `forced` one token at a time through the KV cache (so the decode kernels are used)."""
    cache: dict = {}
    logits = model.forward(ids, cache=cache)
    for t in forced:
        logits = model.forward(torch.tensor([t], device=ids.device), cache=cache)
    return logits[-1].float()


def explain_divergence(ref, custom, ids, want, got, tok, tie_margin: float) -> bool:
    """Feed both models the SAME tokens (the reference's) up to the first differing position and
    compare logits there. Returns True if the flip is a near tie (reference top-2 gap <= tie_margin)."""
    j = next(i for i, (a, b) in enumerate(zip(want, got)) if a != b)
    lr, lc = _decode_logits(ref, ids, want[:j]), _decode_logits(custom, ids, want[:j])
    top = lr.topk(2)
    gap = (top.values[0] - top.values[1]).item()
    print(f"  first divergence at generated token {j}: ref {tok.decode([want[j]])!r} vs custom {tok.decode([got[j]])!r}")
    print(f"  same inputs through the decode path: logits max|diff|={(lr - lc).abs().max().item():.3e}, "
          f"ref top-2 gap={gap:.3e} ({tok.decode([int(top.indices[0])])!r} vs {tok.decode([int(top.indices[1])])!r}), "
          f"custom picks {tok.decode([int(lc.argmax())])!r}")
    tie = gap <= tie_margin
    print(f"  -> {'near tie: fp16 noise flipped it' if tie else 'NOT a near tie: suspect a kernel in the decode path'}")
    return tie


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
    ap.add_argument("--max-new-tokens", type=int, default=16, help="tokens for the generation check")
    ap.add_argument("--tie-margin", type=float, default=0.1,
                    help="a generation flip counts as fp16 noise if the reference's top-2 logit gap is below this")
    ap.add_argument("--gemm-variant", type=int, default=0, choices=[0, 1],
                    help="GEMM kernel: 0 = WMMA (default), 1 = ldmatrix + mma.sync (needs the gemm op from csrc/)")
    ap.add_argument("--bench-decode", type=int, default=0, metavar="N",
                    help="after the check, time N greedy decode steps and print tok/s and effective GB/s")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=5)
    args = ap.parse_args()

    use = set(args.use.split(",")) if args.use else None
    print("op backends:")
    ops = build_ops(use)
    if args.gemm_variant and ops["gemm"] is not TORCH_OPS["gemm"]:
        base_gemm, variant = ops["gemm"], args.gemm_variant
        ops["gemm"] = lambda x, w: base_gemm(x, w, variant)
        print(f"gemm variant {variant}")

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    ref = Qwen3Ref.from_pretrained(args.model_dir, device=args.device)
    custom = Qwen3Custom(ref.cfg, ref.w, ops)  # shares weights, no second copy on the GPU
    ids = torch.tensor(tok(args.prompt)["input_ids"], device=args.device)

    ok = compare(ref, custom, ids)

    # compare() is a single full-sequence pass. Generation also exercises gemv, kv_write
    # and argmax (greedy tokens can differ on a near tie in fp16).
    want = ref.generate(ids, max_new_tokens=args.max_new_tokens)
    got = custom.generate(ids, max_new_tokens=args.max_new_tokens)
    print(f"prompt: {args.prompt}")
    print(f"custom output: {tok.decode(got)}")
    print(f"greedy generation identical: {got == want}")
    if got != want:
        print(f"  ref    {want}\n  custom {got}")
        ok = ok and explain_divergence(ref, custom, ids, want, got, tok, args.tie_margin)
    print("PASS" if ok else "FAIL")
    if args.bench_decode:
        bench_decode(custom, ids, args.bench_decode)
    if args.profile:
        # Random ids: only the shape matters for timing.
        pids = torch.randint(0, ref.cfg.vocab_size, (args.seq_len,), device=args.device)
        profile_kernels(ref, custom, pids, args.warmup, args.iters)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()

