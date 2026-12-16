"""Op registry: each op is the PyTorch reference until its .cu in csrc/ is compiled in its place.

To add a kernel:
    a. write csrc/<op>.cu with the kernel, a launcher taking torch tensors, and a
       PYBIND11_MODULE exporting it under the op name (working example: csrc/rmsnorm.cu)
    b. add it to TORCH_OPS and OP_SOURCES below
    c. add a per-op test comparing it to the reference
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from .models import qwen3_ref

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
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
    ops = dict(TORCH_OPS)
    for name, rel in OP_SOURCES.items():
        src = os.path.join(root, rel)
        if os.path.isfile(src) and (use is None or name in use):
            ops[name] = _build_kernel(name, src)
            print(f"  op {name:8s} -> CUDA kernel ({rel})")
        else:
            print(f"  op {name:8s} -> PyTorch reference")
    return ops
