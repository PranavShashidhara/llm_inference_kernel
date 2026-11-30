# 01. Prefill vs decode, and the roofline

## 1. Two phases of one request

```
prompt (S tokens) ──PREFILL──▶ KV cache filled, first output token
                                │
                  ┌─────────────┘
                  ▼
          DECODE: 1 token in ──▶ 1 token out ──▶ ... repeat until EOS / max_tokens
```

| | Prefill | Decode |
|---|---|---|
| Tokens processed per forward | $S$ (the whole prompt, hundreds to $10^5$) | 1 per sequence |
| Matmul shape | $[S\times d]\cdot[d\times n]$, a real GEMM | $[1\times d]\cdot[d\times n]$, a GEMV (per sequence) |
| Attention | $S\times S$ causal scores | 1 query against $T$ cached keys |
| Bottleneck | **compute** (tensor-core FLOPs) | **memory bandwidth** (weights and KV) |
| Metric it drives | **TTFT** (time to first token) | **TPOT / ITL** (time per output token) |
| Parallelism available | across tokens | only across *requests* (batch) |

In `qwen3_ref.py`, `generate` does exactly this: the first `forward(input_ids, cache=cache)` is prefill, then every `forward(torch.tensor([nxt]), cache=cache)` is a decode step with $S=1$.

## 2. Arithmetic intensity

$$\text{AI}=\frac{\text{FLOPs}}{\text{bytes moved from memory}}\quad[\text{FLOP/byte}]$$

Hardware has a **ridge point**:

$$\text{AI}_{ridge}=\frac{\text{peak FLOP/s}}{\text{peak bytes/s}}$$

- If a kernel's AI $<$ ridge, it is **memory-bound**: time $\approx$ bytes / bandwidth.
- If AI $>$ ridge, it is **compute-bound**: time $\approx$ FLOPs / peak.

Roofline attainable performance: $\min(\text{peak FLOP/s},\ \text{AI}\times\text{BW})$.

Round numbers for intuition (dense BF16/FP16, not spec-sheet-exact):

| GPU class | Peak FLOP/s | HBM BW | Ridge (FLOP/B) |
|---|---|---|---|
| A100 | about 300 T | about 2 TB/s | about 150 |
| H100 SXM | about 1000 T | about 3.35 TB/s | about 300 |
| RTX 4090 | about 165 T | about 1 TB/s | about 160 |

## 3. Why decode is memory-bound

A linear layer with weight $W\in\mathbb{R}^{n\times d}$ (fp16: $2nd$ bytes) applied to a batch of $B$ tokens:

- FLOPs $=2Bnd$
- Bytes $\approx 2nd$ (weights dominate when $B$ is small) $+\ 2B(n+d)$ (activations)

$$\text{AI}\approx\frac{2Bnd}{2nd}=B\ \ \text{FLOP/byte}$$

So **AI $\approx$ batch size.** At $B=1$, AI is about 1, against a ridge of about 300, so a GPU is about 300× under-utilised in FLOPs. Every decode step must stream *all* the weights through the memory system to do almost no math per byte.

Corollaries:
- **Batch-1 decode time $\approx$ model bytes / bandwidth.** A 3.4 GB fp16 model on 1 TB/s gives about 3.4 ms per token, so a ceiling of about 300 tok/s *no matter how many FLOPs the GPU has*.
- To become compute-bound you need $B\gtrsim$ ridge (hundreds of concurrent sequences), limited in practice by KV memory.
- Halving weight bytes (INT8/FP8) roughly doubles batch-1 decode speed, which is why quantization helps decode so much.

## 4. Why prefill is compute-bound

With $S$ prompt tokens, a linear layer has AI $\approx S$. For $S\gtrsim$ a few hundred it exceeds the ridge, so tensor-core throughput matters. Attention at prefill costs $O(S^2)$ and dominates at long prompts. Memory-efficient kernels (FlashAttention) are needed so the $S\times S$ matrix isn't written to HBM.

Prefill FLOPs $\approx 2\cdot N_{params}\cdot S$ (linear layers) $+\ 4\,L\,H\,d_h\,S^2/2$ (causal attention: QK and PV, with the factor of 1/2 from causality).

## 5. Attention at decode is memory-bound at *any* batch size

For attention, each sequence has its own KV cache, so batching doesn't share anything:
- Per sequence per layer: read $2\,T\,H_{kv}\,d_h$ elements.
- FLOPs per sequence per layer: $4\,T\,H\,d_h$.
- Bytes (fp16) $=2\cdot2\,T\,H_{kv}\,d_h=4\,T\,H_{kv}\,d_h$, so AI $=\dfrac{4\,T\,H\,d_h}{4\,T\,H_{kv}\,d_h}=\dfrac{H}{H_{kv}}=G$, the GQA group size. That is a tiny number of about 1 to 8 (up to about 128 for MLA after weight absorption).

So **decode attention never becomes compute-bound by batching.** Its cost grows with total KV bytes, which is the reason for GQA/MLA, KV quantization, and sparse or sliding attention.

## 6. Latency vs throughput trade-off

- Larger batch gives higher **throughput** (tokens/s across all users) because weight reads are shared, but per-step time rises once compute or KV traffic grows, so **per-user latency** worsens.
- Online serving picks the largest batch that still meets latency SLOs. Offline or batch jobs push batch as high as memory allows.

```
tokens/s
  ▲           ______ compute-bound plateau
  │        _/
  │      _/   ← memory-bound: throughput ∝ batch (weights amortised)
  │    _/
  └────────────────▶ batch size
```

## 7. Interference between phases

A long prefill running in the same batch as decodes stalls those decodes (a "generation stall" or latency spike), because the step takes as long as the slowest piece. Remedies: **chunked prefill** and **prefill-decode disaggregation** (see 03).

## 8. Quick estimation recipes

- Decode step time (batch $B$, weights $W$ bytes, total KV bytes $K$): $t \approx \max\!\big(\tfrac{W+K}{BW_{mem}},\ \tfrac{2N_{params}B}{\text{FLOP/s}}\big)$.
- Prefill time: $\approx 2N_{params}S/\text{FLOP/s}$ at realistic utilisation (about 40 to 70% of peak).
- Real systems add: kernel-launch gaps (CPU overhead), non-GEMM ops, communication, and sampling. Those are the 10 to 40% a profiler will show.
