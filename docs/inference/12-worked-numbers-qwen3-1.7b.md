# 12. Worked numbers: Qwen3-1.7B

Concrete arithmetic for the repo's model, so the abstract formulas in 01 to 11 have numbers attached. Config values come from the model's `config.json` as I remember it, so check them against `models/Qwen3-1.7B/config.json`.

$L=28,\ d=2048,\ H=16,\ H_{kv}=8,\ d_h=128,\ d_{ff}=6144,\ V=151936$, tied embeddings.

## 1. Parameters

| Part | Formula | Params |
|---|---|---|
| $W_q$ | $2048\times(16\cdot128)$ | 4,194,304 |
| $W_k$ | $2048\times(8\cdot128)$ | 2,097,152 |
| $W_v$ | same | 2,097,152 |
| $W_o$ | $(16\cdot128)\times2048$ | 4,194,304 |
| gate, up, down | $3\times2048\times6144$ | 37,748,736 |
| norms (2 layer norms and q/k norms) | $2\cdot2048+2\cdot128$ | 4,352 |
| **per layer** | | **50,336,000** |
| 28 layers | | 1,409,408,000 |
| embedding (tied LM head) | $151936\times2048$ | 311,164,928 |
| **total** | | **about 1.72 B** |

(The "1.7B" name and the "1.4B non-embedding" figure both fall out.)

## 2. Weight memory

| Precision | Bytes | Size |
|---|---|---|
| fp16 / bf16 | $1.72\text{B}\times2$ | about 3.44 GB (3.2 GiB) |
| FP8 / INT8 | $\times1$ | about 1.72 GB |
| INT4 (g128, about 4.5 bpw) | | about 0.97 GB |

## 3. KV cache

Per token: $2\cdot28\cdot8\cdot128\cdot2\ \text{B}=114{,}688\ \text{B}=112\ \text{KiB}$ (fp16). With FP8 KV it is 56 KiB.

| Context | KV per sequence (fp16) |
|---|---|
| 1k | 112 MiB |
| 4k | 448 MiB |
| 32k | 3.5 GiB |

**Capacity on an 80 GB H100** (90% utilisation gives 72 GB, minus 3.44 GB weights, minus about 4 GB workspace, leaving about 64 GB): $64\times10^9/114688\approx 5.6\times10^5$ tokens of KV, which is about **136 concurrent 4k-token sequences**.

## 4. FLOPs

- Linear layers: about $2\times1.72\text{B}\approx 3.4$ GFLOP per token (the embedding lookup is free, but the LM head matmul is included in the 1.72B since tied).
- Prefill attention (causal): $\approx 4\,L\,H\,d_h\,S^2/2$. For $S=1000$: $4\cdot28\cdot16\cdot128\cdot10^6/2\approx0.115$ TFLOP.
- **Prefill of 1000 tokens** $\approx 3.44+0.115\approx3.56$ TFLOP.
  - RTX 4090 (about 165 TFLOP/s fp16, at about 50% utilisation = 82 T): about **43 ms**.
  - H100 (about 1000 T, at about 50% = 500 T): about **7 ms**.
- Decode attention per token at context $T$: $4\,L\,H\,d_h\,T=4\cdot28\cdot16\cdot128\,T\approx0.23\,T$ MFLOP (tiny compared with weights until $T\sim10^4$).

## 5. Decode ceiling at batch 1 (memory-bound)

Bytes read per token $\approx$ all weights (3.44 GB fp16) + KV ($T\times112$ KiB).

| Hardware (BW) | fp16 weights | INT4 weights |
|---|---|---|
| RTX 4090 (about 1.0 TB/s) | $3.44/1000\approx3.4$ ms, about **290 tok/s** | about 1.0 ms, about 1000 tok/s |
| H100 SXM (about 3.35 TB/s) | about 1.0 ms, about **970 tok/s** | about 0.3 ms, about 3400 tok/s |
| Apple M-series (about 100 GB/s) | about 34 ms, about 29 tok/s | about 9.7 ms, about 100 tok/s |

These are **upper bounds**. Real engines reach about 50 to 80% of them, and a naive reference like `qwen3_ref.py` is far below, because of launch overhead, unfused ops, fp32 casts and `torch.cat` on the cache.

## 6. Batching changes the picture

H100, fp16 weights, context $T=2048$ for each sequence. Per decode step:

| Batch $B$ | Weight bytes | KV bytes ($B\cdot T\cdot112\text{KiB}$) | Step time (bytes/3.35 TB/s) | Tokens/s |
|---|---|---|---|---|
| 1 | 3.44 GB | 0.23 GB | about 1.1 ms | about 900 |
| 16 | 3.44 GB | 3.8 GB | about 2.2 ms | about 7,400 |
| 64 | 3.44 GB | 15.0 GB | about 5.5 ms | about 11,600 |
| 128 | 3.44 GB | 30.1 GB | about 10.0 ms | about 12,800 |

Observations:
1. Throughput rises almost linearly at first, because weight reads are amortised.
2. By $B\approx16$ to $32$ at $T=2048$, **KV reads exceed weight reads**. Attention traffic becomes the floor, so throughput saturates around 13k tok/s. It grows *only* by cutting KV bytes (FP8 KV, GQA, sliding window) and not by adding compute.
3. Compute check: at $B=128$, FLOPs $\approx128\times3.4\text{G}=435$ GFLOP in 10 ms, which is about 44 TFLOP/s, or only about 4% of H100 peak. Decode stays **memory-bound** throughout.

## 7. Where the reference implementation leaves speed on the table

Looking at `qwen3_ref.py` against the numbers above:

| Reference behaviour | Cost | Fix |
|---|---|---|
| `torch.cat` on the cache every step | copies the whole $T\times112$ KiB each step, an extra read+write | preallocate and write in place, or paged blocks |
| `repeat_interleave` of K/V to $H$ heads | materialises $G\times$ the KV in memory, every layer and step | GQA-aware attention kernel (share KV tile) |
| `einsum` scores in fp32 with $[H,S,T]$ materialised | $O(T)$ extra traffic at decode, $O(T^2)$ at prefill | fused FlashAttention and flash-decoding |
| Logits for all $S$ positions at prefill | $S\times151936\times2048$ extra FLOPs, an $S\times V$ buffer | LM head only on the last token |
| `rmsnorm` as many unfused ops with fp32 temporaries | several HBM round trips | one fused kernel |
| Separate q, k, v and gate, up GEMMs | 5 small launches and weight reads | fused QKV and gate-up GEMMs |
| Python loop and per-op launch | CPU-bound at decode | CUDA graphs, `torch.compile`, persistent kernels |
| fp16 weights only | 3.44 GB per token | FP8 or INT4 weights |
| One sequence at a time | AI $\approx 1$ | continuous batching |

## 8. Tiny calculator (paste into Python)

```python
def kv_bytes_per_token(L, kv_heads, head_dim, bytes_per=2):
    return 2 * L * kv_heads * head_dim * bytes_per

def params_dense(L, d, H, Hkv, dh, dff, V, tied=True):
    attn = d*H*dh + 2*d*Hkv*dh + H*dh*d
    ffn = 3*d*dff
    emb = V*d * (1 if tied else 2)
    return L*(attn+ffn+2*d+2*dh) + emb + d

def decode_tok_s(weight_bytes, kv_bytes, bw_bytes_s):
    return bw_bytes_s / (weight_bytes + kv_bytes)       # per-sequence ceiling at batch 1

cfg = dict(L=28, d=2048, H=16, Hkv=8, dh=128, dff=6144, V=151936)
P   = params_dense(**cfg)                                # ≈ 1.72e9
kvt = kv_bytes_per_token(cfg["L"], cfg["Hkv"], cfg["dh"])  # 114688
print(P/1e9, kvt/1024, decode_tok_s(P*2, 1000*kvt, 1.0e12))
```

## 9. Exercises

1. Recompute the table in section 6 for **FP8 KV** and see where the saturation point moves.
2. Do the same arithmetic for Llama-3.1-8B (32 layers, 8 KV heads, $d_h=128$). When does its KV traffic overtake its weight traffic?
3. Estimate the speculative-decoding gain (07) for $\alpha=0.7,\ \gamma=4$ and a 0.5B draft model, with $c\approx0.3$ (the draft is nearly a third of the cost of the 1.7B target). Does it still help? (Hint: $c$ this large hurts a lot.)
4. Using the roofline, predict decode tok/s on your GPU, then **measure** `generate()` and explain the gap with the table in section 7.
