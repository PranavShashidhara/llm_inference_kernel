# tinyinfer (RTX 2080 Ti edition)

A from-scratch, single-GPU LLM inference engine with hand-written **CUDA** kernels, built to understand how vLLM works and to benchmark against it. Targets an **RTX 2080 Ti (Turing, sm_75, 11 GB)**.

> `tinyinfer` is a placeholder name. Rename as you like.
> Nothing here is built or tested yet. Commands below are the planned interface.

## What this is

- Runs one dense decoder-only LLM end to end on one GPU, in fp16 (Turing has no native bf16).
- First model: Qwen3-1.7B (about 3.4 GB of weights).
- Contiguous, preallocated KV cache and an existing attention kernel. Custom kernels replace PyTorch ops one at a time: RMSNorm, QK-norm, RoPE, KV cache write, SwiGLU, greedy sampling.
- Benchmarked against HF eager and vLLM on the same model and workload.
- The MLP sits behind a small interface (`layers/mlp.py`, `DenseMLP` first), so the MLP block can be swapped later without touching attention, KV cache or the runner.

## What this is not

- Not a production server. No multi-GPU, speculative decoding, LoRA or multimodal support.
- No paged KV cache or continuous-batching scheduler.
- Not trying to beat vLLM on throughput. The goal is to learn, measure and explain the gap.

## Hardware notes (2080 Ti)

| Property | Value |
|---|---|
| Compute capability | 7.5 (build with `-arch=sm_75`) |
| Memory | 11 GB GDDR6, 616 GB/s |
| FP16 tensor peak | 53.8 TFLOPS (FP32 accumulate) |
| Not available | bf16, `cp.async`, FP8, `mma m16n8k16` |

Rough batch-1 decode ceiling: about 616 GB/s divided by weight bytes per token, which is about 180 tok/s for Qwen3-1.7B in fp16. See [ARCHITECTURE.md](ARCHITECTURE.md) sections 0 and 2 for the full list and the derivations.

## Status

| Milestone | Status |
|---|---|
| M0 Reference forward, HF parity, fp16 range check | not started |
| M1 Decode kernels | not started |
| M2 Dense engine, batch size 1 | not started |
| M3 Baseline comparison (sm_75) | not started |
| M4 Write-up | not started |

## Requirements

- Linux, Python 3.10+, PyTorch with a CUDA build that supports sm_75
- NVIDIA driver and CUDA toolkit 12.x (check with `nvidia-smi` and `nvcc --version`)
- CMake 3.24+
- Optional, for baselines: `transformers`, `vllm` (expect to fiddle with versions and attention backends on Turing)

## Setup

```bash
# confirm the card
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv
# expect: NVIDIA GeForce RTX 2080 Ti, 7.5, 11264 MiB

# build
cmake -S . -B build -DBACKEND=cuda -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j
pip install -e .
```

## Quick start (planned)

```bash
# 1. Reference parity against Hugging Face, fp16
pytest tests/test_model_logits.py

# 2. Kernel tests
pytest tests/

# 3. Generate
python -m tinyinfer.engine --model Qwen/Qwen3-1.7B --dtype fp16 --prompt "Hello" --max-tokens 64
```

## Benchmarks (planned)

```bash
python bench/kernel_bench.py
python bench/e2e_bench.py --model Qwen/Qwen3-1.7B --dtype fp16 --batch-sizes 1 4 16
python bench/run_hf.py    --model Qwen/Qwen3-1.7B --dtype fp16
python bench/run_vllm.py  --model Qwen/Qwen3-1.7B --dtype fp16
```

Reported: decode tokens/s and percent of 616 GB/s (batch 1), time to first token, and throughput across batch sizes. Every result records the GPU, driver, CUDA and library versions, commit hash and command line. Baseline versions, flags and any sm_75 patches are written down.

## Repository layout

```
python/tinyinfer/   engine, KV cache, model runner, models, layers
csrc/               CUDA kernels, bindings
tests/              per-kernel, per-layer and full-model correctness tests
bench/              kernel and end-to-end benchmarks, baseline runners
docs/               profiles, write-up
LEARNING_LOG.md     predictions and surprises per section
```

## Study notes

- [`docs/qwen3-ref-forward-math.md`](docs/qwen3-ref-forward-math.md): equations behind each step of `qwen3_ref.py`
- [`docs/forward-pass-explained.md`](docs/forward-pass-explained.md): forward pass walkthrough

## Correctness policy

Every kernel has a PyTorch reference and a test over shapes and edge cases. Full-model logits are compared to Hugging Face, and an accuracy eval (perplexity plus a small benchmark subset) runs before any performance number is reported.

## Working method

Build section by section with tests. Write a prediction before each run, go from naive to optimized while measuring, and log what surprised you. Get end-to-end generation working with PyTorch ops first, then replace them with your kernels one at a time.

## Roadmap

1. Dense model on the 2080 Ti, correct and benchmarked (M0 to M3).
2. Write-up (M4).

Later, only if approved: an MoE phase that swaps the MLP block for a router, permutation, grouped GEMM and combine.