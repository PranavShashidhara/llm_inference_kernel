# tinyinfer on an RTX 2080 Ti: write-up (draft)

**Draft.** The kernel numbers below were measured on the 2080 Ti on 2026-12-15, before the accuracy eval existed.
Per the correctness policy, treat them as provisional until `bench/accuracy_eval.py` passes on the GPU.
No baseline comparison has been run yet.

## What was built

A single-GPU, batch-1, greedy engine for Qwen3-1.7B in fp16: hand-written CUDA kernels (RMSNorm, RoPE, SwiGLU,
GEMM, GEMV, argmax, KV cache write, decode and prefill attention), a preallocated KV cache, and a pure-PyTorch
reference used as the oracle. The MLP sits behind `layers/mlp.py`.

## Correctness so far

- Reference vs Hugging Face fp16: logits relative L2 2-3e-3, generation identical on 4 prompts.
- fp16 range: peak |x| 12568, 19% of the fp16 maximum.
- Custom kernels match the reference per op. In the full model one greedy run diverged at a near tie
  (top-2 logit gap 1.6e-2).
- Accuracy eval (perplexity, ARC-Easy subset): **not yet run**.

## Kernel results

| Measure | Result |
|---|---|
| Full forward, 512 tokens | 53.91 ms, 1.19x the PyTorch reference |
| Batch-1 decode | 7.71 ms/token, 129.7 tok/s, 446 GB/s effective, 72% of the 179 tok/s ceiling |
| GEMV (LM head) | 583 GB/s, matching torch |
| GEMM, standalone | 0.67-0.91x of cuBLAS |
| Decode attention | 7.7-18.6x faster than the PyTorch ops (T = 2048 and 512) |

Details: [gemm_tuning.md](gemm_tuning.md), [attention.md](attention.md), [changelog.md](changelog.md).

## Where the time goes (decode)

GEMV is about 86% of kernel time at about 550 GB/s, so decode is limited by memory bandwidth. The rest is
RMSNorm (about 0.37 ms/token), many tiny PyTorch kernels and the short prompt prefill inside the timed region.

## Lessons

- Asking for 2 blocks/SM by shrinking the GEMM K-tile made it slower (+4.8%), despite the occupancy argument.
- Rebuilding the RoPE table in every layer cost about 1.9 ms/token; building it once per forward fixed it.

## Versus baselines (to be filled in)

`bench/e2e_bench.py`, `bench/run_hf.py` and `bench/run_vllm.py` share one workload and timing method and append
to `bench/results.jsonl`.

| Backend | Prompt length | TTFT (ms) | Decode (tok/s) |
|---|---|---|---|
| tinyinfer | | not measured | not measured |
| HF eager | | not measured | not measured |
| vLLM | | not measured | not measured |

## Still to add

Baseline table and versions, the explanation of the gaps, roofline and timeline figures (needs `ncu` and `nsys`).
