# Kernels for Efficient Qwen3 Inference

How many kernels to write: **12 core**, **~20 with fusions**, **25–30 for a production-style engine**, plus an optional **megakernel** that merges everything.

Status: only `csrc/rmsnorm.cu` exists so far.

## Tier 1: Core kernels (12)

These are enough for a correct Qwen3 forward pass.

| # | Kernel | Notes |
|---|--------|-------|
| 1 | Embedding lookup | Gather |
| 2 | RMSNorm | Done (`csrc/rmsnorm.cu`) |
| 3 | GEMM | QKV, O, gate/up, down and lm_head projections. One tiled kernel, reused |
| 4 | GEMV / skinny GEMM | Decode runs batch×1 tokens, so it is memory-bound and needs its own kernel |
| 5 | QK-norm | Per-head RMSNorm on Q and K. Specific to Qwen3 |
| 6 | RoPE | Applied to Q and K |
| 7 | KV-cache write/append | Scatter into the cache |
| 8 | Prefill attention | Flash-style, causal, GQA. Compute-bound |
| 9 | Decode attention | Flash-decoding / split-KV. Memory-bound, reads the whole cache |
| 10 | SwiGLU | `SiLU(gate) * up`, elementwise |
| 11 | Residual add | Elementwise |
| 12 | Sampling | Argmax, temperature, top-k, top-p |

## Tier 2: Fusions (~6–8 more)

- Residual add + RMSNorm
- QK-norm + RoPE + KV-cache write
- Fused gate+up GEMM with a SwiGLU epilogue
- GEMM with a residual-add epilogue
- Fused QKV projection (one GEMM instead of three)
- Final norm + lm_head + argmax
- Fused top-k / top-p sampling

## Tier 3: Serving features (~8–10 more)

- **Paged attention**: block-table indirection for the KV cache
- **Chunked prefill** and mixed prefill/decode batching
- **Prefix caching**: block copy and hash kernels
- **Quantization**: INT8/FP8/INT4 GEMM, dequant kernel, KV-cache quantization
- **Speculative decoding**: tree-attention and verify kernels
- **Tensor-parallel all-reduce**, ideally fused with residual add and norm
- **Logit processors**: repetition penalty and similar
- **CUDA graphs**: not a kernel, but removes launch overhead at decode

## Tier 4: Megakernel (the "merge it all" kernel)

One persistent kernel that runs a whole decoder layer, or the entire forward pass, in a single launch.

**Why**
- At decode, each op is tiny and launch/sync overhead is a large share of the time.
- Intermediates (normed activations, Q/K/V, attention output, MLP hidden) stay in registers, shared memory or L2 instead of round-tripping through HBM.
- Weight loads for the next op can be prefetched while the current op computes.

**How it works**
- Launch one thread block per SM and loop over layers inside the kernel.
- Each block pulls work items (tiles of GEMM, attention heads, norm rows) from a static schedule or a task queue.
- Dependencies between ops (e.g. attention needs all of K/V written) are enforced with global-memory flags or grid-wide barriers, not kernel boundaries.
- The ops from Tiers 1 and 2 become device functions called from this one kernel.

**Costs**
- Hard to write and debug: register and shared-memory pressure, deadlock risk with inter-block sync.
- Mostly pays off for small-batch decode. For prefill and large batches the GEMMs dominate and separate kernels are about as fast.
- Build it last, after the individual kernels are correct and benchmarked. Those are your baseline and your unit tests.

**Intermediate step**: fuse per sub-block first (attention block, then MLP block), then merge into a full layer, then the full model. CUDA graphs capture most of the launch-overhead win with far less work.

## Suggested order

1. RMSNorm (done)
2. GEMM
3. RoPE
4. Decode attention
5. SwiGLU
6. Remaining Tier 1 kernels
7. Tier 2 fusions
8. Tier 3 features
9. Tier 4 megakernel

Decode attention and GEMV matter most for tokens/sec, because decode is bound by memory bandwidth.

KV caching is mostly kernels 7 and 9 in Tier 1, with paged attention added in Tier 3.
