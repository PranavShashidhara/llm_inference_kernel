# tinyinfer on an RTX 2080 Ti: write-up (draft)

Measured on an RTX 2080 Ti (driver 580.196.07, PyTorch 2.15.0+cu132, CUDA 13.2, transformers 5.24.1) on
2026-12-16. The accuracy eval passed. The only baseline so far is Hugging Face eager; vLLM has not been run.
The code on the GPU box was copied with `rsync`, so the result records say `commit: unknown`; it was the
`m4-writeup` code (`4e32b5f`).

## What was built

A single-GPU, batch-1, greedy engine for Qwen3-1.7B in fp16: hand-written CUDA kernels (RMSNorm, RoPE, SwiGLU,
GEMM, GEMV, argmax, KV cache write, decode and prefill attention), a preallocated KV cache, and a pure-PyTorch
reference used as the oracle. The MLP sits behind `layers/mlp.py`.

## Correctness so far

- Reference vs Hugging Face fp16: logits relative L2 2-3e-3, generation identical on 4 prompts.
- fp16 range: peak |x| 12568, 19% of the fp16 maximum.
- Custom kernels match the reference per op. In the full model one greedy run diverged at a near tie
  (top-2 logit gap 1.6e-2).

Accuracy eval (`bench/accuracy_eval.py`, 8192 tokens of WikiText-2, 100 ARC-Easy questions):

| Implementation | Perplexity | Accuracy |
|---|---|---|
| HF eager | 24.0086 | 0.710 |
| PyTorch reference | 24.0044 | 0.710 |
| tinyinfer (CUDA kernels) | 24.0084 | 0.700 |

The one-question accuracy difference is within the eval's 0.02 limit.

## Kernel results

From the 2026-12-15 kernel session ([changelog.md](changelog.md)).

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

## Versus Hugging Face eager

Batch 1, greedy, 128 new tokens, fixed random prompts, median of 5 runs (`bench/results.jsonl`).

| Prompt tokens | TTFT HF (ms) | TTFT tinyinfer (ms) | Decode HF (tok/s) | Decode tinyinfer (tok/s) | Decode speedup |
|---|---|---|---|---|---|
| 32 | 36.9 | 25.4 | 29.3 | 132.6 | 4.5x |
| 512 | 58.9 | 47.4 | 29.2 | 130.5 | 4.5x |
| 2048 | 257.1 | 183.8 | 29.2 | 123.0 | 4.2x |

tinyinfer reaches 69-74% of the 179 tok/s bandwidth ceiling. HF was run three times; decode agreed within 1%,
while its 512-token TTFT varied from 53 to 64 ms, so the TTFT gap at that length is less certain.

**Reading this fairly:** HF eager with its default cache is the floor, not an optimized server. These numbers
do not say how tinyinfer compares with vLLM.

vLLM was not run: the machine's disk did not have room to install it.

## Still to add

A vLLM baseline, an explanation of the gap to it, and roofline and timeline figures (needs `ncu` and `nsys`).
