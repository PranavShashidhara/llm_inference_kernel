# tinyinfer (RTX 2080 Ti edition)

A from-scratch, single-GPU LLM inference engine with hand-written **CUDA** kernels, built to understand how vLLM works and to benchmark against it. Targets an **RTX 2080 Ti (Turing, sm_75, 11 GB)**.

> `tinyinfer` is a placeholder name. Rename as you like.
> Work in progress. The reference model and the first kernels are written but not yet benchmarked on the GPU. Sections marked "planned" are not implemented yet.

## What this is

- Runs one dense decoder-only LLM end to end on one GPU, in fp16 (Turing has no native bf16).
- First model: Qwen3-1.7B (about 3.4 GB of weights).
- Contiguous, preallocated KV cache and an existing attention kernel. Custom kernels replace PyTorch ops one at a time: RMSNorm, QK-norm, RoPE, KV cache write, SwiGLU, greedy sampling.
- Benchmarked against HF eager and vLLM on the same model and workload.
- The MLP sits behind a small interface (planned: `layers/mlp.py`, `DenseMLP` first), so the MLP block can be swapped later without touching attention, KV cache or the runner.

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

Rough batch-1 decode ceiling: about 616 GB/s divided by weight bytes per token, which is about 180 tok/s for Qwen3-1.7B in fp16. See [architecture.md](architecture.md) sections 0 and 2 for the full list and the derivations.

## Status

| Milestone | Status |
|---|---|
| M0 Reference forward, HF parity, fp16 range check | done (`tests/test_hf_parity.py`: logits relL2 2-3e-3 vs HF fp16, no top-1 flips outside ties, generation identical on 4 prompts; peak \|x\| 12568 = 19% of fp16 max) |
| M1 Decode kernels | in progress (`rmsnorm`, `rope`, `swiglu`, `GEMM`, `gemv`, `argmax`, `kv_write` written and matching the reference; attention decode and prefill written and matching the reference, full forward 1.07x vs the PyTorch reference, see [docs/attention.md](docs/attention.md); GEMM at 0.67-0.91x of cuBLAS, see [docs/gemm_tuning.md](docs/gemm_tuning.md)) |
| M2 Dense engine, batch size 1 | not started |
| M3 Baseline comparison (sm_75) | not started |
| M4 Write-up | not started |

## Requirements

- Linux, Python 3.10+, PyTorch with a CUDA build that supports sm_75
- NVIDIA driver and CUDA toolkit 12.x (check with `nvidia-smi` and `nvcc --version`)
- `ninja` and `nvcc` on the PATH (kernels are JIT-compiled by PyTorch, no CMake build)
- Optional, for baselines: `transformers`, `vllm` (expect to fiddle with versions and attention backends on Turing)

## Setup

```bash
# confirm the card
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv
# expect: NVIDIA GeForce RTX 2080 Ti, 7.5, 11264 MiB

# install dependencies (CUDA 12.6 PyTorch wheels, includes ninja)
pip install -r requirements.txt
```

No separate build step: each `csrc/*.cu` file is compiled the first time it is used
(`torch.utils.cpp_extension.load`, `-arch=sm_75`) and cached.

## Quick start

Run from `python/`. Kernel tests are plain scripts that check against PyTorch and print timings:

```bash
cd python
python ../tests/test_rmsnorm.py
python ../tests/test_gemm.py        # also prints TFLOPS vs cuBLAS

# Custom kernels vs the PyTorch reference, layer by layer, with a per-kernel profile.
# --use picks which ops come from csrc/ (default: every op whose .cu exists).
python -m tinyinfer.models.qwen3_custom models/Qwen3-1.7B --use gemm --profile
```

Planned: Hugging Face logits parity test and `python -m tinyinfer.engine` for generation.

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
python/tinyinfer/models/  qwen3_ref.py (PyTorch reference), qwen3_custom.py (routes ops to csrc/)
csrc/                     CUDA kernels (rmsnorm.cu, GEMM.cu), each a PyTorch extension
tests/                    per-kernel correctness tests and benchmarks
src/practice.py           scratch practice file
docs/                     study notes and kernel write-ups
practice/                 scratch notes
(planned) bench/          kernel and end-to-end benchmarks, baseline runners
(planned) LEARNING_LOG.md predictions and surprises per section
```

## Study notes

- [`docs/qwen3-ref-forward-math.md`](docs/qwen3-ref-forward-math.md): equations behind each step of `qwen3_ref.py`
- [`docs/forward-pass-explained.md`](docs/forward-pass-explained.md): forward pass walkthrough
- [`docs/kernels.md`](docs/kernels.md): kernel notes
- [`docs/llm-methods/`](docs/llm-methods/README.md): architectures, attention variants, RoPE, MoE, training recipes, model families
- [`docs/inference/`](docs/inference/README.md): prefill vs decode, KV cache, batching, attention kernels, quantization, speculative decoding, parallelism
- [`docs/distributed-training/`](docs/distributed-training/README.md): memory math, DP, ZeRO/FSDP, TP, PP, EP/CP, FP8, communication, reliability
- [`docs/compiler/`](docs/compiler/README.md): compiler and lowering notes

## Correctness policy

Every kernel has a PyTorch reference and a test over shapes and edge cases. Full-model logits are compared to Hugging Face, and an accuracy eval (perplexity plus a small benchmark subset) runs before any performance number is reported.

## Working method

Build section by section with tests. Write a prediction before each run, go from naive to optimized while measuring, and log what surprised you. Get end-to-end generation working with PyTorch ops first, then replace them with your kernels one at a time.

## Roadmap

1. Dense model on the 2080 Ti, correct and benchmarked (M0 to M3).
2. Write-up (M4).

Later, only if approved: an MoE phase that swaps the MLP block for a router, permutation, grouped GEMM and combine.