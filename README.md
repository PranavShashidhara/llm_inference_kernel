# tinyinfer (RTX 2080 Ti edition)

A from-scratch, single-GPU LLM inference engine with hand-written **CUDA** kernels, built to understand how vLLM works and to benchmark against it. Targets an **RTX 2080 Ti (Turing, sm_75, 11 GB)**.

> `tinyinfer` is a placeholder name. Rename as you like.
> Work in progress. The kernels and engine are written; the accuracy eval and baseline comparison still have to be run on the GPU.

## What this is

- Runs one dense decoder-only LLM end to end on one GPU, in fp16 (Turing has no native bf16).
- First model: Qwen3-1.7B (about 3.4 GB of weights).
- Contiguous, preallocated KV cache and an existing attention kernel. Custom kernels replace PyTorch ops one at a time: RMSNorm, QK-norm, RoPE, KV cache write, SwiGLU, greedy sampling.
- Benchmarked against HF eager and vLLM on the same model and workload.
- The MLP sits behind a small interface (`layers/mlp.py`, `DenseMLP`), so the MLP block can be swapped later without touching attention, KV cache or the runner.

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
| M2 Dense engine, batch size 1 | written (`tinyinfer.engine`), tested on CPU with a tiny model; not yet run on the GPU |
| M3 Baseline comparison (sm_75) | scripts written (`bench/`), not yet run; vLLM runner untested |
| M4 Write-up | draft in [docs/writeup.md](docs/writeup.md) |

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

```bash
# generate
cd python
python -m tinyinfer.engine --model ../models/Qwen3-1.7B --prompt "Hello" --max-tokens 64   # add --chat for a chat prompt
cd ..

# tests: engine (no GPU needed), then each kernel (GPU; plain scripts that check against PyTorch)
pytest tests/test_engine.py
python tests/test_rmsnorm.py
python tests/test_gemm.py                        # also prints TFLOPS vs cuBLAS

# full model: Hugging Face vs reference, then reference vs custom kernels
python tests/test_hf_parity.py models/Qwen3-1.7B
python tests/check_custom.py models/Qwen3-1.7B
```

## Accuracy eval and benchmarks

```bash
pip install datasets                             # for the default WikiText-2 and ARC-Easy sets
python bench/accuracy_eval.py --model models/Qwen3-1.7B --backends hf ref engine   # run this first
python bench/e2e_bench.py --model models/Qwen3-1.7B
python bench/run_hf.py    --model models/Qwen3-1.7B
python bench/run_vllm.py  --model models/Qwen3-1.7B                                # needs vllm
python bench/profile_custom.py models/Qwen3-1.7B --profile --bench-decode 128
```

The three end-to-end scripts report time to first token and decode tokens/s at batch 1, and record the GPU,
driver, CUDA and library versions, commit hash and command line in `bench/results.jsonl`.

## Repository layout

```
python/tinyinfer/         engine.py, ops.py (PyTorch or CUDA per op), layers/mlp.py, models/
csrc/                     CUDA kernels, each a PyTorch extension
tests/                    kernel, engine and full-model checks
bench/                    accuracy eval, end-to-end benchmarks, baseline runners, profiler
src/practice.py           scratch practice file
docs/                     study notes, kernel write-ups, writeup.md
(planned) LEARNING_LOG.md predictions and surprises per section
```

## Study notes

- [`docs/qwen3-ref-forward-math.md`](docs/qwen3-ref-forward-math.md): equations behind each step of `qwen3_ref.py`
- [`docs/forward-pass-explained.md`](docs/forward-pass-explained.md): forward pass walkthrough
- [`docs/kernels.md`](docs/kernels.md): kernel notes
- [`docs/llm-methods/`](docs/llm-methods/README.md): architectures, attention variants, RoPE, MoE, training recipes, model families
- [`docs/inference/`](docs/inference/README.md): prefill vs decode, KV cache, batching, attention kernels, quantization, speculative decoding, parallelism
- [`docs/distributed-training/`](docs/distributed-training/README.md): memory math, DP, ZeRO/FSDP, TP, PP, EP/CP, FP8, communication, reliability

## Correctness policy

Every kernel has a PyTorch reference and a test over shapes and edge cases. Full-model logits are compared to Hugging Face, and an accuracy eval (perplexity plus a small benchmark subset) runs before any performance number is reported.

## Working method

Build section by section with tests. Write a prediction before each run, go from naive to optimized while measuring, and log what surprised you. Get end-to-end generation working with PyTorch ops first, then replace them with your kernels one at a time.

## Roadmap

1. Dense model on the 2080 Ti, correct and benchmarked (M0 to M3).
2. Write-up (M4).

Later, only if approved: an MoE phase that swaps the MLP block for a router, permutation, grouped GEMM and combine.