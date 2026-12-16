# tinyinfer (RTX 2080 Ti edition)

A from-scratch, single-GPU LLM inference engine with hand-written **CUDA** kernels, built to understand how vLLM and SGLang work and to benchmark against them. This edition targets an **RTX 2080 Ti (Turing, sm_75, 11 GB)**. A ROCm (HIP) port and an MoE phase come later.

> `tinyinfer` is a placeholder name. Rename as you like.
> Nothing here is built or tested yet. Commands below are the planned interface.

## What this is

- Runs one dense decoder-only LLM end to end on one GPU, in fp16 (Turing has no native bf16).
- First model: Qwen3-1.7B (about 3.4 GB of weights). Stretch: Qwen3-4B or Llama-3.2-3B.
- Custom kernels: RMSNorm, QK-norm, RoPE, paged KV cache write, paged decode attention, flash-style prefill attention, SwiGLU, sampling.
- Paged KV cache and a continuous-batching scheduler, in the spirit of vLLM and SGLang.
- Benchmarked against HF eager, vLLM and SGLang on the same model and workload.
- Designed so an MoE model is a second phase: only the MLP block changes.

## What this is not

- Not a production server. No multi-GPU, speculative decoding, LoRA or multimodal support.
- Not trying to beat vLLM or SGLang on throughput. The goal is to learn, measure and explain the gap.

## Hardware notes (2080 Ti)

| Property | Value |
|---|---|
| Compute capability | 7.5 (build with `-arch=sm_75`) |
| Memory | 11 GB GDDR6, 616 GB/s |
| FP16 tensor peak | 53.8 TFLOPS (FP32 accumulate) |
| Not available | bf16, `cp.async`, FP8, `mma m16n8k16` |

Rough batch-1 decode ceiling: about 616 GB/s divided by weight bytes per token, which is about 180 tok/s for Qwen3-1.7B in fp16. See [ARCHITECTURE.md](ARCHITECTURE.md) section 0 and 2 for the full list and the derivations.

## Status

| Milestone | Status |
|---|---|
| M0 Reference forward, HF parity, fp16 range check | not started |
| M1 Decode kernels | not started |
| M2 Dense engine, batch size 1 | not started |
| M3 Flash-style prefill kernel | not started |
| M4 Paged KV + continuous batching | not started |
| M5 ROCm port | not started |
| M6 Baseline comparison (sm_75) | not started |
| M7 MoE phase | not started |
| M8 Write-up | not started |

## Requirements

- Linux, Python 3.10+, PyTorch with a CUDA build that supports sm_75
- NVIDIA driver and CUDA toolkit 12.x (check with `nvidia-smi` and `nvcc --version`)
- CMake 3.24+
- Optional, for baselines: `transformers`, `vllm`, `sglang` (expect to fiddle with versions and attention backends on Turing)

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
python bench/e2e_bench.py --model Qwen/Qwen3-1.7B --dtype fp16 --batch-sizes 1 4 16 64
python bench/run_hf.py     --model Qwen/Qwen3-1.7B --dtype fp16
python bench/run_vllm.py   --model Qwen/Qwen3-1.7B --dtype fp16
python bench/run_sglang.py --model Qwen/Qwen3-1.7B --dtype fp16
```

Reported: decode tokens/s and percent of 616 GB/s (batch 1), time to first token and percent of peak TFLOPs (prefill), throughput across batch sizes. Every result records the GPU, driver, CUDA and library versions, commit hash and command line. Baseline versions, flags and any sm_75 patches are written down.

## Repository layout

```
python/tinyinfer/   engine, scheduler, KV cache manager, model runner, models, layers
csrc/               CUDA kernels, portability header, bindings
tests/              per-kernel, per-layer and full-model correctness tests
bench/              kernel and end-to-end benchmarks, baseline runners
docs/               profiles, porting notes, write-up
LEARNING_LOG.md     predictions and surprises per section
```

## Study notes

Background reading under `docs/`:

- [`docs/qwen3-ref-forward-math.md`](docs/qwen3-ref-forward-math.md): equations behind each step of `qwen3_ref.py`
- [`docs/forward-pass-explained.md`](docs/forward-pass-explained.md): forward pass walkthrough
- [`docs/llm-methods/`](docs/llm-methods/README.md): architectures, attention variants, RoPE, MoE, training recipes, model families
- [`docs/inference/`](docs/inference/README.md): prefill vs decode, KV cache, batching, attention kernels, quantization, speculative decoding, parallelism
- [`docs/distributed-training/`](docs/distributed-training/README.md): memory math, DP, ZeRO/FSDP, TP, PP, EP/CP, FP8, communication, reliability
- [`docs/compiler/`](docs/compiler/README.md): compiler and lowering notes

## Correctness policy

Every kernel has a PyTorch reference and a test over shapes and edge cases. Full-model logits are compared to Hugging Face, and an accuracy eval (perplexity plus a small benchmark subset) runs before any performance number is reported.

## Working method

Build section by section with tests. Write a prediction before each run, go from naive to optimized while measuring, and log what surprised you. Get end-to-end generation working with PyTorch ops first, then replace them with your kernels one at a time.

## Roadmap

1. Dense model on the 2080 Ti, correct and benchmarked (M0 to M4, M6).
2. ROCm port with documented differences (M5).
3. MoE model with quantized weights: router, permute, grouped GEMM, combine (M7).
4. Stretch: CUDA graphs, chunked prefill, prefix caching, INT8 KV cache, W8A8 weights, custom GEMM.

## References

- vLLM and PagedAttention
- SGLang and RadixAttention
- FlashAttention (tiled attention with online softmax)
- NVIDIA CUDA programming guide and Turing architecture whitepaper