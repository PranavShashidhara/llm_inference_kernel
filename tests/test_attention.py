"""Per-op test + benchmark: csrc/attention.cu (decode + prefill) vs the PyTorch attention.

Run from python/:  python ../tests/test_attention.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../python"))
from tinyinfer.models.qwen3_custom import attention_ref, build_ops  # noqa: E402

attn = build_ops({"attention"})["attention"]
H, KVH, D = 16, 8, 128          # Qwen3-1.7B
torch.manual_seed(0)


def make(S, T, qscale=1.0):
    q = (torch.randn(S, H, D, device="cuda") * qscale).half()
    k = torch.randn(T, KVH, D, device="cuda").half()
    v = torch.randn(T, KVH, D, device="cuda").half()
    return q, k, v


def check(name, S, T, mode, qscale=1.0):
    q, k, v = make(S, T, qscale)
    got, want = attn(q, k, v, mode), attention_ref(q, k, v)
    err = (got.float() - want.float()).abs().max().item()
    assert torch.isfinite(got.float()).all(), (name, S, T, "non-finite output")
    assert err < 2e-2, (name, S, T, qscale, err)
    tag = f" qscale={qscale}" if qscale != 1.0 else ""
    print(f"{name:11s} S={S:5d} T={T:5d}{tag} max|diff|={err:.3e} ok")


# Variants: decode v1 (mode 4), decode v2 (mode 1), prefill v1 two-pass (mode 2), prefill v2 single-pass (mode 3).
DECODE = [("decode v1", 4), ("decode v2", 1)]
PREFILL = [("prefill v1", 2), ("prefill v2", 3)]

for name, mode in DECODE:
    # T=1 up to a full 4096 cache; split boundaries around 32/64/128; qscale 4 = peaky softmax
    for T in [1, 2, 7, 31, 32, 33, 63, 64, 65, 129, 1000, 4096]:
        check(name, 1, T, mode)
    check(name, 1, 1000, mode, qscale=4.0)
for name, mode in PREFILL:
    for S in [1, 2, 5, 31, 32, 33, 63, 64, 65, 100, 333, 512]:   # S == T, ragged vs 64-query / 32-key tiles
        check(name, S, S, mode)
    for S, T in [(17, 200), (64, 64 + 129), (3, 4000)]:           # cache offset (S < T)
        check(name, S, T, mode)
    check(name, 333, 333, mode, qscale=4.0)
check("auto", 1, 333, mode=0)
check("auto", 77, 77, mode=0)


def bench(f, it=50):
    for _ in range(5):
        f()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(it):
        f()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / it


for T in [128, 512, 2048, 4096]:
    q, k, v = make(1, T)
    gb = 2 * T * KVH * D * 2 / 1e9                       # K and V bytes read
    for name, f in [("decode v1", lambda: attn(q, k, v, 4)), ("decode v2", lambda: attn(q, k, v, 1)),
                    ("torch", lambda: attention_ref(q, k, v))]:
        ms = bench(f)
        print(f"decode  T={T:5d} {name:10s} {ms * 1e3:8.1f} us  {gb / ms * 1e3:6.1f} GB/s of KV")
for S in [128, 512, 2048]:
    q, k, v = make(S, S)
    fl = 4 * S * S * H * D / 2                            # causal: QK^T and PV on half the matrix
    for name, f in [("prefill v1", lambda: attn(q, k, v, 2)), ("prefill v2", lambda: attn(q, k, v, 3)),
                    ("torch", lambda: attention_ref(q, k, v))]:
        ms = bench(f, it=20)
        print(f"prefill S={S:5d} {name:10s} {ms:8.3f} ms  {fl / ms / 1e9:6.1f} TFLOPS (useful)")
print("PASS")
