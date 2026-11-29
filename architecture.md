# ARCHITECTURE (RTX 2080 Ti edition)

Design document for a from-scratch, single-GPU LLM inference engine with hand-written CUDA kernels, targeting an **RTX 2080 Ti (Turing, sm_75, 11 GB)**. The goal is to understand vLLM and SGLang by building the core pieces myself, then compare against them. A ROCm (HIP) port and an MoE phase come later; the design keeps both possible.

> `tinyinfer` is a placeholder name. Rename freely.
>
> **Picking this up on the 2080 Ti machine without Claude? Jump to section 14 ("Getting started").** It is self-contained: setup, the first day's steps, the exact Qwen3 forward pass to implement, a test and benchmark harness, and troubleshooting. **Section 15 describes every file in the repo** (purpose, contents, function signatures and tensor shapes, and which milestone needs it), assuming none of them exist yet.

---

## 0. Target hardware: what the 2080 Ti changes

The first version of this design assumed an Ampere-class GPU and an 8B bf16 model. The 2080 Ti changes several decisions.

| Fact | Value | Consequence |
|---|---|---|
| Architecture / SMs | Turing TU102, sm_75, 68 SMs | Build with `-arch=sm_75` |
| Memory | 11 GB GDDR6 (about 10.5 GB usable; less if it drives a display) | An 8B fp16 model (16 GB) does not fit. Use a 1.7B to 4B model |
| Memory bandwidth | 616 GB/s | Batch-1 decode is memory-bound; this number sets the ceiling |
| FP16 tensor cores | 53.8 TFLOPS with FP32 accumulate (107.6 with FP16 accumulate) | Use FP32 accumulate for correctness; this is the prefill ceiling |
| INT8 tensor cores | about 215 TOPS | Stretch: W8A8 path |
| L2 cache | 5.5 MB | Small; KV reads stream from DRAM |
| Shared memory | 96 KB L1/shared per SM, 64 KB max per block | Tile sizes are tighter than on Ampere |
| bf16 | **Not supported natively** | Run fp16 end to end, with fp32 accumulation in reductions |
| `cp.async` | **Not available** (needs sm_80) | Software pipelining uses register staging, not async copy |
| `mma.sync` | m16n8k8 (fp16) on sm_75; m16n8k16 needs sm_80 | Use WMMA 16x16x16 or m16n8k8 for any hand-written tensor-core kernel |
| FP8 | None | Quantization means INT8 or INT4 weights, not FP8 |

Specs are from the published Turing/TU102 numbers. Re-check anything you depend on with `nvidia-smi` and `cudaGetDeviceProperties`.

Baseline support on Turing is partial. Upstream FlashAttention 2 requires Ampere or newer. vLLM's V1 engine historically required compute capability 8.0 or higher, and people running a 2080 Ti on it have hit crashes or needed patches. SGLang's FlashInfer path is documented for newer architectures, while its Triton backend runs on CUDA generally. Treat "get vLLM and SGLang running on sm_75" as its own task (M6) and record the exact versions and flags that worked.

---

## 1. Goals and non-goals

### Goals
1. Run one dense decoder-only LLM end to end on the 2080 Ti with my own kernels, in fp16.
2. Match a PyTorch/Hugging Face reference on logits and on a small accuracy eval.
3. Keep the kernels portable enough to port to AMD (HIP) later without a rewrite.
4. Benchmark against vLLM, SGLang and HF eager on the same model, dtype and workload.
5. Make the MLP block swappable so a Mixture-of-Experts (MoE) model is a second phase, not a rewrite.
6. Understand every kernel line by line. Learning is the point, not the line count.

### Non-goals (for now)
- Multi-GPU, tensor or pipeline parallelism.
- Speculative decoding, LoRA serving, multimodal inputs.
- Beating cuBLAS on GEMM (use cuBLAS first).
- Matching vLLM/SGLang on end-to-end throughput. The point is to explain the gap with profiles.

---

## 2. Model scope

| Phase | Model | Why |
|---|---|---|
| 1a | Qwen3-1.7B, fp16 (about 3.4 GB weights) | Fits with lots of room for KV cache; fast to iterate; plain dense decoder |
| 1b (stretch) | Qwen3-4B or Llama-3.2-3B, fp16 (about 6 to 8 GB) | Tighter memory; forces real KV cache management |
| 2 | Small MoE (OLMoE-1B-7B, quantized to fit) | Adds routing and grouped GEMM; 7B total params need INT4/INT8 on 11 GB |

Architecture (Llama/Qwen style): token embedding, N blocks, final RMSNorm, LM head. Each block is RMSNorm, GQA attention with RoPE, residual add, RMSNorm, SwiGLU MLP, residual add. Qwen3 adds a per-head RMSNorm on Q and K (QK-norm) before RoPE, so the kernel list below includes it. Read all dimensions from the model config; check them against the checkpoint rather than trusting this document.

**fp16 risk.** Qwen3 is trained in bf16. fp16 has a smaller range, and some activations can overflow to inf. Milestone M0 includes a check: run the reference in fp16 and compare against bf16/fp32 logits. If a model overflows, options are fp32 accumulation in specific places, keeping the residual stream in fp32, or switching models (Llama-3.2 is a common fallback). Decide this before writing any kernel.

### Memory budget (derive, then confirm in code)

KV bytes per token = 2 (K and V) x layers x kv_heads x head_dim x 2 bytes.

- Qwen3-1.7B (28 layers, 8 KV heads, head_dim 128): 112 KiB per token. With about 6 GiB left for KV after weights and workspace, that is roughly 50k tokens.
- Qwen3-4B (36 layers, 8 KV heads, head_dim 128): 144 KiB per token. With about 2 GiB for KV, that is roughly 14k tokens.

### Roofline ceilings (batch-1 decode)

Ceiling tokens/s is about 616 GB/s divided by bytes of weights read per token. For Qwen3-1.7B (about 3.4 GB read, including the LM head) that is about 180 tok/s; for a 4B model (about 8 GB) about 77 tok/s. Real kernels reach maybe 75 to 90% of peak bandwidth, so the target is 70 to 85% of these ceilings. Compute the exact ceiling from the real checkpoint size.

---

## 3. High-level system

```
                 ┌────────────────────────────────────────────┐
  requests ────► │ Frontend: tokenizer, sampling params       │
                 └───────────────────┬────────────────────────┘
                                     ▼
                 ┌────────────────────────────────────────────┐
                 │ Scheduler: waiting/running queues,         │
                 │ continuous batching, prefill vs decode     │
                 └───────────┬───────────────────┬────────────┘
                             │ block allocs      │ batch (token ids,
                             ▼                   │ positions, block tables)
                 ┌───────────────────────┐       ▼
                 │ KV Cache Manager      │  ┌─────────────────────────┐
                 │ paged blocks, free    │◄─┤ Model Runner            │
                 │ list, block tables    │  │ builds inputs, runs     │
                 └───────────┬───────────┘  │ forward, samples        │
                             │              └───────────┬─────────────┘
                             ▼                          ▼
                 ┌────────────────────────────────────────────────────┐
                 │ Model (layers) ──► Ops layer ──► Kernels (CUDA)    │
                 └────────────────────────────────────────────────────┘
```

Single process, single GPU. One engine loop: schedule, run, sample, update state, emit tokens.

---

## 4. Repository layout

```
tinyinfer/
├── README.md
├── ARCHITECTURE.md
├── LEARNING_LOG.md             # predictions, surprises, mistakes per section
├── CMakeLists.txt              # CUDA backend (sm_75); HIP backend later
├── python/tinyinfer/
│   ├── engine.py               # engine loop
│   ├── scheduler.py            # continuous batching
│   ├── kv_cache.py             # paged KV block manager
│   ├── sampler.py              # greedy / top-k / top-p / temperature
│   ├── model_runner.py         # input prep, forward, sampling
│   ├── config.py               # model + engine config
│   ├── loader.py               # safetensors weight loading
│   ├── models/
│   │   ├── base.py             # DecoderModel, Block, MLP interface
│   │   ├── qwen3.py            # phase 1
│   │   └── moe_model.py        # phase 2
│   ├── layers/
│   │   ├── attention.py
│   │   ├── mlp_dense.py        # DenseMLP (SwiGLU)
│   │   ├── mlp_moe.py          # MoEMLP (phase 2)
│   │   ├── norm.py
│   │   └── rope.py
│   └── ops/                    # thin Python bindings, one per kernel
├── csrc/
│   ├── include/
│   │   ├── portability.h       # warp size, shuffles, vector loads, MMA wrappers
│   │   └── dtypes.h            # half only on sm_75; bf16 path compiled out
│   ├── kernels/
│   │   ├── rmsnorm.cu
│   │   ├── qk_norm.cu
│   │   ├── rope.cu
│   │   ├── swiglu.cu
│   │   ├── paged_attn_decode.cu
│   │   ├── flash_attn_prefill.cu
│   │   ├── kv_cache_write.cu
│   │   ├── sampling.cu
│   │   └── moe/                # phase 2: router, permute, grouped_gemm, combine
│   └── bindings.cpp
├── tests/
│   ├── test_kernels_*.py       # each kernel vs PyTorch reference
│   ├── test_model_logits.py    # full model vs Hugging Face
│   └── test_engine_e2e.py
├── bench/
│   ├── kernel_bench.py         # per-kernel time, bandwidth, TFLOPs
│   ├── e2e_bench.py            # throughput / latency sweeps
│   ├── run_vllm.py
│   ├── run_sglang.py
│   └── run_hf.py
└── docs/
    ├── profiles/               # nsys / ncu outputs and notes
    └── writeup.md              # results and analysis
```

---

## 5. Core components

### 5.1 Model and layers
- `DecoderModel` owns the embedding, a list of `Block`s, the final norm and the LM head.
- `Block` holds `norm1`, `attention`, `norm2`, and `mlp`.
- **MLP interface** (the key extensibility point):

```python
class MLP(Protocol):
    def forward(self, hidden_states: Tensor) -> Tensor: ...
```

`DenseMLP` (SwiGLU: gate and up projections, SiLU, multiply, down projection) is phase 1. `MoEMLP` implements the same interface in phase 2. `Block` never knows which one it has.

### 5.2 Ops layer
Each kernel gets a thin Python op with a pure-PyTorch reference next to it. Tests call both and compare. Benchmarks call both too.

### 5.3 Scheduler (continuous batching)
- Queues: `waiting`, `running`, `finished`.
- Each step, build a batch: **prefill** for new sequences, **decode** for running ones.
- Start simple: separate prefill and decode steps (no chunked prefill).
- Admission control: admit a sequence only if the KV cache manager can allocate enough blocks. Preempt (recompute) the newest sequence if blocks run out mid-decode. On 11 GB this will actually trigger, which makes it a good test.

### 5.4 KV cache manager (paged)
- A pool of fixed-size blocks per layer: `[num_blocks, block_size, num_kv_heads, head_dim]` for K and V, in fp16.
- Each sequence has a block table mapping logical block index to physical block id.
- Free-list allocator. Block size is tunable (start at 16 tokens).
- Later extension (SGLang-style): a radix tree over token prefixes for prefix sharing with reference-counted blocks.
- Stretch: INT8 KV cache to double capacity on this small card.

### 5.5 Model runner
- Packs the batch into flat tensors: token ids, position ids, sequence lengths, block tables, slot mappings.
- Runs the forward pass, computes logits for the last token of each sequence, calls the sampler.
- Optional later: CUDA graph capture of the decode step for fixed batch sizes. At 1.7B scale, launch overhead is a large share of decode time, so graphs matter more here than on a big model.

### 5.6 Sampler
Greedy first, then temperature, top-k and top-p, on the GPU to avoid a host round trip per step. The vocabulary is large (about 152k for Qwen3), so top-k/top-p over the full logits is a real kernel, not a toy.

---

## 6. Kernel plan

Decode is memory-bound and shows kernel quality most clearly, so decode kernels come first.

| # | Kernel | Bound by | sm_75 notes |
|---|---|---|---|
| 1 | RMSNorm (+ residual add) | memory | Warp/block reduction in fp32; half2 vector loads |
| 2 | QK-norm (Qwen3) | memory | Per-head RMSNorm on Q and K; fuse with RoPE once correct |
| 3 | RoPE | memory | In place on Q and K; fuse with KV cache write |
| 4 | KV cache write | memory | Scatter K/V into paged blocks via slot mapping |
| 5 | Paged attention (decode) | memory | GQA aware, online softmax, fp32 accumulators; no cp.async, so use plain vector loads and tune occupancy |
| 6 | SwiGLU fusion | memory | Fuse SiLU(gate) x up |
| 7 | Flash-style attention (prefill) | compute | FlashAttention-1 style; WMMA 16x16x16 fp16 with fp32 accumulate; tiles must fit 64 KB shared |
| 8 | Sampling | memory | Top-k/top-p over 152k vocab |
| 9 | GEMMs | compute | cuBLAS first; custom only as a stretch |
| 10 | MoE router, permute, grouped GEMM, combine | mixed | Phase 2 |

Each kernel follows one loop: PyTorch reference, naive CUDA kernel, correctness test, benchmark, optimize, re-test, record numbers.

---

## 7. Portability (CUDA now, HIP later)

One source tree; the backend is chosen at build time. For now only CUDA exists, and `portability.h` keeps the seams clean so the HIP port (M5) is a port and not a rewrite.

- Write kernels in CUDA C++. Isolate in `portability.h`: warp size (never hard-code 32), shuffles and ballots, vectorized loads, matrix-core wrappers (WMMA on NVIDIA; MFMA/WMMA on AMD), half types.
- Per-arch tuning lives in tables (tile sizes, block sizes, unroll factors), not in kernel bodies.
- The 2080 Ti is a poor proxy for AMD (warp 32 vs wavefront 64 on CDNA, no `cp.async`, different matrix instructions). Record every difference you hit in `docs/porting-notes.md` when M5 starts.

---

## 8. Correctness strategy

1. **Per-kernel tests:** compare to the PyTorch reference over shapes, edge cases (odd lengths, batch 1, long contexts, block-boundary lengths) and fp16 tolerances.
2. **Layer tests:** one block against the reference block.
3. **Full-model logits:** compare to Hugging Face on fixed prompts; track max and mean absolute error per layer to find where drift starts.
4. **Accuracy eval:** perplexity on a fixed text set plus a small benchmark subset against baseline numbers.
5. **Greedy determinism:** greedy decoding must match the reference token for token on short prompts.
6. **fp16 range check:** log max absolute activation per layer; flag anything near 65504.

No performance number is reported unless the correctness tests pass for that configuration.

---

## 9. Benchmarking and profiling

### Metrics
- **Decode, batch 1:** tokens/s and achieved bandwidth as a percentage of 616 GB/s.
- **Prefill:** time to first token and achieved TFLOPs against the FP16/FP32-accumulate peak (53.8 TFLOPS).
- **Throughput:** tokens/s at batch 1, 4, 16, 64 (until the KV cache runs out).
- **Latency:** time to first token and inter-token latency at a fixed request rate.

### Baselines (same model, dtype, input/output lengths)
- HF eager (the floor), vLLM and SGLang. Make sure each runs fp16 with a Turing-compatible attention backend and CUDA graphs on. Record the exact versions, flags and any patches needed on sm_75.
- If a baseline will not run on Turing, say so in the write-up; do not compare against a handicapped configuration.

### Tools
Nsight Systems for timelines and Nsight Compute for per-kernel roofline, memory throughput and stall reasons. Record GPU, driver, CUDA and library versions, commit hash and the full command with every result. Lock clocks or note thermals; consumer cards throttle.

### Reporting
`docs/writeup.md`: results table versus baselines, a roofline view of key kernels, a timeline comparison of where time goes in my engine versus the baselines, and an explanation of the gaps.

---

## 10. MoE upgrade path (phase 2)

Only the MLP slot changes. Attention, norms, RoPE, KV cache and scheduler are reused.

```
MoEMLP.forward(x):
    scores   = router(x)                       # small GEMM
    topk_w, topk_ids = topk(softmax(scores))   # per token
    x_sorted, perm, expert_offsets = permute(x, topk_ids)
    y_sorted = grouped_gemm(x_sorted, expert_weights, expert_offsets)
    y = combine(y_sorted, perm, topk_w)        # weighted sum back to token order
    return y
```

On 11 GB, an MoE with about 7B total parameters only fits quantized (INT4 or INT8 weights), so phase 2 also needs a quantized GEMM path. INT8 tensor cores on Turing make W8A8 a natural fit. Entry criterion: the dense engine matches reference logits and has baseline numbers recorded.

---

## 11. Milestones

| # | Milestone | Done when |
|---|---|---|
| M0 | PyTorch reference forward, HF logit parity, fp16 range check | Logits match HF in fp16; fp16 overflow question answered |
| M1 | Decode kernels | RMSNorm, QK-norm, RoPE, KV write, paged decode attention, SwiGLU pass tests |
| M2 | Dense engine, batch size 1 | End-to-end generation matches reference tokens; tokens/s vs 616 GB/s ceiling recorded |
| M3 | Prefill kernel | Flash-style attention passes tests; TTFT and TFLOPs measured |
| M4 | Paged KV + continuous batching | Concurrent requests served correctly, including preemption when KV runs out |
| M5 | ROCm port | Same tests pass on AMD; porting notes written |
| M6 | Baseline comparison | Tables and profiles versus HF, vLLM, SGLang on sm_75 |
| M7 | MoE phase | `MoEMLP` with router, permute, grouped GEMM, combine, quantized weights |
| M8 | Write-up | `docs/writeup.md` complete |

Stretch: CUDA graphs, chunked prefill, prefix caching (radix tree), INT8 KV cache, W8A8 weights, custom GEMM.

---

## 12. Working method (learning first)

- Before running any kernel, write down a prediction in `LEARNING_LOG.md`: expected output and expected time or bandwidth. Compare afterward and explain misses.
- Go naive to optimized, measuring at each step.
- Derive the math (online softmax, RoPE) and the memory access pattern on paper before coding.
- Read vLLM/SGLang implementations only after struggling with your own version first.
- Use the PyTorch reference as the debugger: bisect layer by layer to find where logits diverge.
- Do not write all kernels before the first end-to-end run. Get M2 working with PyTorch ops and swap kernels in one at a time.
- Do not keep kernel code you cannot explain line by line, including AI-written code.

## 13. Design principles

- Correctness before speed.
- Reference next to every kernel.
- Nothing model-specific in the engine; read dimensions from config.
- Isolate hardware differences in one header and one tuning table.
- Measure, then optimize; record before and after.
- Fair baselines, with versions and flags written down.

---

## 14. Getting started (self-contained, no assistant needed)

Everything below is meant to be followed on the machine with the 2080 Ti. Commands are for Linux (Ubuntu-like). Treat version numbers as things to check, not promises.

### 14.1 Step 0: check the machine (15 min)

```bash
nvidia-smi                                   # driver loads, card is listed
nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.used --format=csv
# expect: NVIDIA GeForce RTX 2080 Ti, 7.5, 11264 MiB, (memory.used = what the desktop already takes)
nvcc --version                               # CUDA toolkit present? (needed to compile kernels)
gcc --version                                # nvcc only accepts certain host gcc versions
python3 --version                            # 3.10+
free -h && df -h .                           # system RAM and disk (model + build cache need several GB)
```

If `nvcc` is missing, install the CUDA toolkit 12.x from NVIDIA (or `conda install -c nvidia cuda-toolkit`). If memory.used is already above about 500 MB, the desktop is using the card; consider running headless or from a TTY/SSH to get all 11 GB.

### 14.2 Step 1: Python environment

```bash
mkdir tinyinfer && cd tinyinfer
git init
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
# Install a PyTorch CUDA wheel from the selector at pytorch.org (pick CUDA 12.x). Then:
pip install transformers safetensors huggingface_hub pytest numpy ninja
```

`ninja` is required for the JIT kernel build in 14.5. Verify PyTorch sees the card and that its build includes sm_75:

```python
import torch
print(torch.__version__, torch.version.cuda)
print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))  # (7, 5)
print(torch.cuda.get_arch_list())                                          # should contain 'sm_75'
print((torch.randn(1024, 1024, device="cuda", dtype=torch.half) @ torch.randn(1024, 1024, device="cuda", dtype=torch.half)).float().abs().mean())
```

If `sm_75` is missing from the arch list or the matmul errors with "no kernel image is available", install a different PyTorch build. This is the most common first failure on old cards.

### 14.3 Step 2: get the model

```bash
huggingface-cli download Qwen/Qwen3-1.7B --local-dir models/Qwen3-1.7B
cat models/Qwen3-1.7B/config.json
```

Read `config.json` and write the numbers into `LEARNING_LOG.md`: `hidden_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `intermediate_size`, `rms_norm_eps`, `rope_theta`, `vocab_size`, `tie_word_embeddings`. Recompute section 2's KV-per-token and roofline numbers from these. If they differ from this document, the config is right.

### 14.4 Step 3: repo skeleton

```bash
mkdir -p python/tinyinfer/{models,layers,ops} csrc/{include,kernels} tests bench docs/profiles
touch python/tinyinfer/__init__.py python/tinyinfer/ops/__init__.py
printf ".venv/\nmodels/\n__pycache__/\n*.egg-info/\nbuild/\n*.pickle\n*.nsys-rep\n*.ncu-rep\n" > .gitignore
# copy ARCHITECTURE.md and README.md into the repo root, then
git add -A && git commit -m "skeleton"
```

Add a minimal `pyproject.toml` (package dir `python/`) and `pip install -e .`, or simply run with `PYTHONPATH=python`.

### 14.5 Step 4: prove the kernel toolchain works (before any real kernel)

Create `csrc/kernels/smoke.cu` containing a trivial `__global__` kernel (for example add 1 to every element) plus a host wrapper taking a half tensor and a `PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)` block. Build it with the shared loader below, run it, and compare to PyTorch. Do this first so toolchain problems (nvcc, gcc, arch flags) are separated from kernel bugs.

`python/tinyinfer/ops/_build.py`:

```python
from pathlib import Path
from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parents[3]

def load_ext(name, sources, verbose=True):
    return load(
        name=name,
        sources=[str(ROOT / "csrc" / s) for s in sources],
        extra_include_paths=[str(ROOT / "csrc" / "include")],
        extra_cuda_cflags=["-O3", "-lineinfo", "-gencode=arch=compute_75,code=sm_75"],
        verbose=verbose,
    )
```

The first build takes a minute or more; later runs hit the cache (under `~/.cache/torch_extensions`). `-lineinfo` lets Nsight Compute map SASS back to your source lines. Do not use `--use_fast_math`; it changes numerics and you want to compare against a reference.

### 14.6 Step 5: M0, the PyTorch reference (do this before any CUDA)

Goal: your own plain-PyTorch forward pass matches Hugging Face logits in fp16. No custom kernels yet. Three scripts:

1. **`tests/golden.py`:** load the HF model in fp16 on the GPU with `output_hidden_states=True`. For 3 or 4 fixed prompts, save the input ids, the per-layer hidden states, the final logits, and the greedy continuation of 32 tokens to `golden.pt`. This is your ground truth.
2. **`python/tinyinfer/models/qwen3_ref.py`:** a from-scratch forward that reads weights directly from the `.safetensors` files (do not import HF model classes). Implement exactly this, per layer:
   - `h = rmsnorm(x, input_layernorm.weight)`
   - `q = h @ Wq.T`, `k = h @ Wk.T`, `v = h @ Wv.T` (no biases); reshape to `[seq, heads, head_dim]`
   - **QK-norm:** RMSNorm over `head_dim` on each Q head and each K head, using `q_norm.weight` and `k_norm.weight`, before RoPE
   - RoPE with `rope_theta`, "rotate-half" layout: split the head dimension into two halves `(x1, x2)`, output `(x1*cos - x2*sin, x2*cos + x1*sin)`, with frequencies `theta^(-2i/head_dim)` for `i` in `0..head_dim/2`
   - GQA: each KV head serves `num_attention_heads / num_key_value_heads` query heads
   - causal softmax attention with scale `1/sqrt(head_dim)`, softmax in fp32
   - `o_proj`, then residual add
   - `h = rmsnorm(x, post_attention_layernorm.weight)`; MLP is `down(silu(gate(h)) * up(h))`; residual add
   - RMSNorm is `x * rsqrt(mean(x^2) + eps) * weight`, computed in fp32, then cast back to fp16
   - after the last layer: final norm, then `lm_head` (if `tie_word_embeddings` is true, it is the embedding matrix)
3. **`tests/test_model_logits.py`:** run your forward on the golden prompts and compare layer by layer against the saved hidden states. Print max and mean absolute error per layer. Find the first layer where error jumps, and fix that op. Finish by checking that greedy decoding reproduces the golden 32 tokens exactly.

**fp16 range check (do this in the same pass):** log `x.abs().max()` of the residual stream after each layer. Anything creeping toward 65504, or any inf/NaN in the logits, means fp16 overflow. Write down what you see in `LEARNING_LOG.md`. If it overflows, try the same model with the residual stream kept in fp32, and if that does not fix it, switch to Llama-3.2-1B/3B (the config values change; the structure is the same minus QK-norm).

Your reference will be slow (no KV cache yet; recompute the full sequence each step is fine). That is intended: it is the spec, not the product. Next, make it use a simple KV cache so that decode processes one token at a time. That matches how the real engine will call your kernels.

### 14.7 Step 6: M1, your first kernel (RMSNorm)

Pattern for every kernel from here on: reference function, kernel file, test, benchmark, log.

`csrc/kernels/rmsnorm.cu` (skeleton; the kernel body is yours to write):

```cpp
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAStream.h>

__global__ void rmsnorm_kernel(const half* __restrict__ x, const half* __restrict__ w,
                               half* __restrict__ out, int hidden, float eps) {
    // TODO: one block per row. Accumulate sum of squares in fp32,
    // block-reduce (warp shuffle, then shared memory across warps),
    // then write out[i] = x[i] * rsqrt(mean + eps) * w[i].
}

torch::Tensor rmsnorm(torch::Tensor x, torch::Tensor w, double eps) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kHalf, "x must be a CUDA half tensor");
    TORCH_CHECK(x.is_contiguous() && w.is_contiguous(), "inputs must be contiguous");
    auto out = torch::empty_like(x);
    int hidden = x.size(-1);
    int rows = x.numel() / hidden;
    // TODO: choose block size, launch on c10::cuda::getCurrentCUDAStream()
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("rmsnorm", &rmsnorm); }
```

Write the kernel in stages and measure each: (1) one thread per row, naive; (2) one block per row with a block reduction; (3) vectorized `half2` loads; (4) tune block size. Before running each version, write your predicted GB/s in `LEARNING_LOG.md`.

`python/tinyinfer/ops/rmsnorm.py`:

```python
import torch
from ._build import load_ext

_ext = load_ext("tinyinfer_rmsnorm", ["kernels/rmsnorm.cu"])
rmsnorm = _ext.rmsnorm

def rmsnorm_ref(x, w, eps):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (y * w.float()).to(x.dtype)
```

`tests/test_kernels_rmsnorm.py`:

```python
import pytest, torch
from tinyinfer.ops.rmsnorm import rmsnorm, rmsnorm_ref

@pytest.mark.parametrize("rows", [1, 3, 17, 1024])
@pytest.mark.parametrize("hidden", [2048, 2560])
def test_rmsnorm(rows, hidden):
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.half)
    w = torch.randn(hidden, device="cuda", dtype=torch.half)
    torch.testing.assert_close(rmsnorm(x, w, 1e-6), rmsnorm_ref(x, w, 1e-6), rtol=2e-3, atol=2e-3)
```

`bench/kernel_bench.py` pattern (CUDA events, warmup, then average many iterations):

```python
import torch

def bench(fn, iters=200, warmup=20):
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters): fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / iters * 1e-3   # seconds per call

# bytes moved by RMSNorm: read x, write out, read w
# rows, hidden = 1024, 2048
# t = bench(lambda: rmsnorm(x, w, 1e-6))
# gbps = (2 * rows * hidden * 2 + hidden * 2) / t / 1e9
# print(f"{gbps:.0f} GB/s = {gbps / 616 * 100:.0f}% of peak")
```

Use a large `rows` so the kernel is not launch-bound, and compare against `rmsnorm_ref` as a sanity floor. Profile with:

```bash
nsys profile -o profiles/rmsnorm python bench/kernel_bench.py              # timeline
ncu --set full -k regex:rmsnorm -o profiles/rmsnorm python bench/kernel_bench.py   # per-kernel detail
```

In Nsight Compute, look at DRAM throughput as a percent of peak, achieved occupancy, and the warp stall reasons. Then move on in the order of section 6: QK-norm, RoPE, KV write, paged decode attention, SwiGLU. Swap each into your reference model one at a time and re-run the logit-parity test after every swap.

### 14.8 Memory checks while you work

```bash
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv -l 1
```

```python
torch.cuda.memory_allocated(); torch.cuda.max_memory_allocated()   # live tensors / peak
free, total = torch.cuda.mem_get_info()                            # what is left on the device
```

After loading weights, `mem_get_info()` free memory minus a safety margin (about 1 GB for activations and workspace) is the budget for the paged KV cache.

### 14.9 `LEARNING_LOG.md` template

```
## <date> <kernel or section>
Prediction: <expected output / time / GB/s, and why>
Result: <what happened>
Surprise: <what I got wrong>
Fix / lesson: <one or two lines>
```

### 14.10 Suggested first week

| Day | Do | Done when |
|---|---|---|
| 1 | Steps 0 to 4 (machine check, env, model, skeleton, smoke kernel) | Smoke kernel builds and matches PyTorch; config numbers logged |
| 2 | Step 5: `golden.py` and the reference forward up to layer-by-layer parity | Per-layer error is small for all layers |
| 3 | Finish M0: full-logit parity, greedy token match, fp16 range check, KV-cache decode in the reference | Greedy output matches HF for 32 tokens |
| 4 | RMSNorm kernel versions 1 and 2, test, bench | Test passes; GB/s recorded |
| 5 | RMSNorm vectorized + QK-norm kernel | RMSNorm near the bandwidth peak for large inputs; QK-norm passes |
| 6 | RoPE and KV write kernels | Both pass tests |
| 7 | Plug M1 kernels into the reference model; re-run parity; write up the week | Model runs with your kernels and still matches golden tokens |

### 14.11 Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `no kernel image is available for execution on the device` | Build or PyTorch lacks sm_75. Check `torch.cuda.get_arch_list()`; use `-gencode=arch=compute_75,code=sm_75`; reinstall a PyTorch build that includes sm_75 |
| `unsupported GNU version` from nvcc | Host gcc is newer than the CUDA toolkit allows. Install an older gcc and point `CC`/`CXX` (or `-ccbin`) at it |
| `Ninja is required to load C++ extensions` | `pip install ninja` |
| Build uses the wrong CUDA | Set `CUDA_HOME` to the toolkit that matches `nvcc --version` |
| CUDA out of memory | Desktop is using VRAM; model too large; or the PyTorch cache is holding memory. Check `nvidia-smi`, call `torch.cuda.empty_cache()`, reduce KV blocks |
| NaN or inf in outputs | fp16 overflow (see the range check) or a bug in your reduction (accumulate in fp32) |
| Kernel runs but results are wrong only for some shapes | Boundary handling (hidden size not a multiple of the vector width or block size). Add that shape to the test grid |
| Illegal memory access, errors surface later | Run with `CUDA_LAUNCH_BLOCKING=1` and `compute-sanitizer python your_test.py` |
| Benchmark numbers jump around | Warm up first, use many iterations, check `nvidia-smi -q -d CLOCK` for throttling, close other GPU jobs |
| bf16 error or warning | Turing has no native bf16; use `torch.float16` everywhere |

### 14.12 Where to look things up

- CUDA C++ Programming Guide (memory hierarchy, warp shuffles, WMMA) and the Turing architecture whitepaper.
- The Hugging Face `modeling_qwen3.py` source, to settle any doubt about the exact forward pass. Open it only after you have written your version.
- vLLM `csrc/` and SGLang `sgl-kernel/` for production versions of each kernel, again only after you have struggled with yours.

---

## 15. File-by-file spec (what goes in each file)

Assume none of these files exist yet. Each entry says what the file is for, what it contains, and which milestone needs it. Create files only when their milestone starts; an empty file is not progress.

### 15.1 Conventions used by every file

- **dtype:** fp16 for weights, activations and KV cache. Accumulate reductions and softmax in fp32.
- **Packed token layout:** a batch is a flat list of tokens, not a padded `[batch, seq]` grid. `T` is the total number of tokens in the step. Hidden states are `[T, hidden]`.
- **Per-step metadata tensors** (all on the GPU, built by the model runner):
  - `positions`: `[T]` int32, the position of each token within its own sequence
  - `slot_mapping`: `[T]` int32, the flat KV slot where each token's K/V is written (`block_id * block_size + offset`)
  - `block_tables`: `[B, max_blocks]` int32, logical-to-physical block ids per sequence
  - `seq_lens`: `[B]` int32, total tokens (cached plus new) per sequence
  - `cu_seqlens`: `[B+1]` int32, cumulative token counts for prefill (sequence `i` spans `cu_seqlens[i]:cu_seqlens[i+1]`)
- **KV cache per layer:** `k_cache` and `v_cache`, each `[num_blocks, block_size, num_kv_heads, head_dim]`, fp16.
- **Q/K/V shapes:** `q` is `[T, num_heads, head_dim]`, `k` and `v` are `[T, num_kv_heads, head_dim]`.
- **Every kernel op** has the same three parts: a `.cu` file, a Python wrapper plus a `*_ref` pure-PyTorch function in `ops/`, and a test in `tests/`.

### 15.2 Root files

| File | Contents | Needed from |
|---|---|---|
| `README.md` | Project summary, status table, setup, how to run tests and benchmarks. Update the status table after each milestone | M0 |
| `ARCHITECTURE.md` | This design document. Update it when a decision changes, and say why | M0 |
| `LEARNING_LOG.md` | One entry per kernel or section using the template in 14.9: prediction, result, surprise, lesson. Also paste the config numbers from `config.json` at the top | M0 |
| `pyproject.toml` | Package metadata, `package-dir` pointing at `python/`, dependencies (torch, transformers, safetensors, numpy, pytest), optional `[bench]` extra for vllm and sglang, and later a console-script entry point `tinyinfer = tinyinfer.engine:main` | M0 |
| `CMakeLists.txt` | Not needed while you JIT-compile kernels with `torch.utils.cpp_extension.load`. Add it later for a proper build: `project(... LANGUAGES CXX CUDA)`, `CMAKE_CUDA_ARCHITECTURES 75`, find Torch, one library target for all kernels plus the bindings, and an option `-DBACKEND=cuda|hip` | After M4 |
| `.gitignore` | `.venv/`, `models/`, `build/`, `__pycache__/`, profiler outputs, `*.pickle` | M0 |

### 15.3 `python/tinyinfer/` (engine code)

| File | Contents | Needed from |
|---|---|---|
| `config.py` | `ModelConfig` dataclass populated from `config.json` (hidden_size, num_layers, num_heads, num_kv_heads, head_dim, intermediate_size, rms_norm_eps, rope_theta, vocab_size, tie_word_embeddings, max_position_embeddings), with a `from_pretrained(dir)` constructor. `EngineConfig` dataclass: dtype, block_size (16), max_num_seqs, max_model_len, gpu_memory_fraction | M0 |
| `loader.py` | `load_weights(model_dir) -> dict[str, Tensor]`: reads all `*.safetensors` shards onto the GPU in fp16. Includes the name mapping from checkpoint keys (for example `model.layers.{i}.self_attn.q_proj.weight`) to your module attributes, and handles tied embeddings | M0 |
| `models/base.py` | `DecoderModel`, `Block`, and the `MLP` and `Attention` protocols (section 5.1). `forward(input_ids, positions, kv_caches, attn_metadata) -> logits`. No model-specific numbers anywhere | M0 |
| `models/qwen3_ref.py` | The pure-PyTorch reference model from 14.6. Slow and simple; kept forever as the spec and debugger | M0 |
| `models/qwen3.py` | The real model: same structure as the reference, but each op calls your kernels through `ops/` and attention reads and writes the paged KV cache | M2 |
| `models/moe_model.py` | MoE variant that swaps `MoEMLP` into `Block` based on config | M7 |
| `layers/norm.py` | `RMSNorm` module: holds the weight, calls `ops.rmsnorm` (and the fused residual variant) | M1 |
| `layers/rope.py` | Builds the `cos_sin_cache` tensor `[max_pos, head_dim]` once at load time; `RotaryEmbedding.forward(q, k, positions)` calls `ops.rope` | M1 |
| `layers/attention.py` | `Attention` module: QKV projections (cuBLAS via `torch.matmul`), QK-norm, RoPE, KV cache write, then dispatches to `paged_attn_decode` or `flash_attn_prefill` depending on the batch, then `o_proj` | M1 / M3 |
| `layers/mlp_dense.py` | `DenseMLP`: gate and up projections (can be one fused weight `[2*I, H]`), `ops.swiglu`, down projection | M1 |
| `layers/mlp_moe.py` | `MoEMLP` with the same `forward(x)` interface; router, permute, grouped GEMM, combine | M7 |
| `ops/_build.py` | `load_ext(name, sources)` JIT loader from 14.5 | M0 |
| `ops/<kernel>.py` | One per kernel. Each exposes the compiled op and a `<kernel>_ref` pure-PyTorch version with identical signature | M1 on |
| `kv_cache.py` | `BlockAllocator`: free list of block ids, `allocate(n)`, `free(ids)`, `num_free()`. `KVCacheManager`: allocates the GPU pools (sized from free memory, see 14.8), tracks each sequence's block table, `can_allocate(seq)`, `append_slot(seq)`, `free(seq)`. Later: ref-counted blocks and a radix tree for prefix sharing | M4 |
| `scheduler.py` | `Sequence` (token ids, state, block table, sampling params), `Scheduler` with `waiting`/`running`/`finished` queues. `schedule() -> Batch` chooses prefill or decode, checks `can_allocate`, and preempts the newest sequence when blocks run out | M4 |
| `model_runner.py` | `ModelRunner.execute(batch)`: builds `positions`, `slot_mapping`, `block_tables`, `seq_lens`, `cu_seqlens` as GPU tensors, runs the model, picks the last-token logits per sequence, calls the sampler. Later: CUDA graph capture of decode | M2 |
| `sampler.py` | `sample(logits, params) -> token ids`: greedy first (`argmax`), then temperature, top-k, top-p. First in PyTorch, later your kernel | M2 |
| `engine.py` | `Engine` class tying tokenizer, scheduler, KV cache manager and model runner together. `add_request(prompt, params)`, `step()` (schedule, run, sample, update sequences, return finished tokens), `generate(prompts)`. Plus `main()` for the CLI | M2 (batch 1), M4 (batching) |

### 15.4 `csrc/` (CUDA code)

| File | Contents | Needed from |
|---|---|---|
| `include/dtypes.h` | `using scalar_t = half;` plus small helpers: `half2` load/store, fp16 to fp32 conversion, a `static_assert` or `#error` if compiled for bf16 on sm_75 | M1 |
| `include/portability.h` | `WARP_SIZE` constant, `warp_reduce_sum/max` using `__shfl_xor_sync`, `block_reduce_sum`, a `ceil_div` helper, and later macro wrappers for matrix instructions. The only file that should know about NVIDIA versus AMD | M1 |
| `kernels/smoke.cu` | Trivial kernel used to prove the toolchain (14.5). Delete once real kernels exist | M0 |
| `kernels/rmsnorm.cu` | `rmsnorm(x[T,H], w[H], eps) -> out[T,H]` and a fused `rmsnorm_add(x, residual, w, eps)` that updates the residual in place and returns the normalized output. One block per row, fp32 reduction | M1 |
| `kernels/qk_norm.cu` | `qk_norm_(q[T,nh,hd], k[T,nkv,hd], wq[hd], wk[hd], eps)` in place: RMSNorm over `head_dim` independently for each head | M1 |
| `kernels/rope.cu` | `rope_(q, k, positions[T], cos_sin_cache[max_pos, hd])` in place, rotate-half layout. Later fuse with `qk_norm` and the KV write | M1 |
| `kernels/kv_cache_write.cu` | `kv_cache_write(k[T,nkv,hd], v[T,nkv,hd], k_cache, v_cache, slot_mapping[T])`: scatter each token's K and V into the paged pool | M1 |
| `kernels/paged_attn_decode.cu` | `paged_attn_decode(q[B,nh,hd], k_cache, v_cache, block_tables[B,maxblk], seq_lens[B], scale) -> out[B,nh,hd]`. One query token per sequence; reads K/V through the block table; GQA aware; online softmax with fp32 accumulators. Start with one warp or block per (sequence, head), then split long sequences across blocks and merge | M1 |
| `kernels/swiglu.cu` | `swiglu(gate_up[T,2I]) -> out[T,I]` computing `silu(gate) * up` in fp32, output fp16 | M1 |
| `kernels/flash_attn_prefill.cu` | `flash_attn_prefill(q[T,nh,hd], k[T,nkv,hd], v[T,nkv,hd], cu_seqlens[B+1], scale) -> out[T,nh,hd]`, causal, tiled with online softmax. Start with a naive tiled version in plain CUDA cores, then move the two matmuls onto WMMA 16x16x16 fp16 with fp32 accumulate. Tiles must fit 64 KB shared memory | M3 |
| `kernels/sampling.cu` | `top_k_top_p_sample(logits[B,V], temperature, top_k, top_p, seeds)`; large-vocab reduction and sort or selection | After M2 |
| `kernels/moe/router_topk.cu` | Softmax over expert scores and top-k per token, returns `topk_weights[T,k]`, `topk_ids[T,k]` | M7 |
| `kernels/moe/permute.cu` | Group token copies by expert; returns sorted activations, permutation and `expert_offsets` | M7 |
| `kernels/moe/grouped_gemm.cu` | One launch running every expert's matmul over its contiguous token range, with INT8 or INT4 dequantization inside | M7 |
| `kernels/moe/combine.cu` | Un-permute and sum expert outputs weighted by `topk_weights` | M7 |
| `bindings.cpp` | Not needed while each `.cu` file has its own `PYBIND11_MODULE`. Create it when moving to a single CMake-built extension that registers all ops (ideally via `torch.library` so ops work with `torch.compile`) | After M4 |

### 15.5 `tests/`

| File | Contents | Needed from |
|---|---|---|
| `golden.py` | Script, not a test: runs Hugging Face once and saves prompts, per-layer hidden states, logits and greedy tokens to `golden.pt` | M0 |
| `conftest.py` | Shared fixtures: skip if no CUDA, fixed seeds, a `device` fixture, default tolerances for fp16 | M0 |
| `test_model_logits.py` | Your reference (and later your engine model) versus `golden.pt`: per-layer max/mean error, final logits, greedy token match | M0 |
| `test_kernels_<name>.py` | One per kernel. Parametrize over shapes including edge cases: batch 1, odd lengths, lengths at block boundaries, the largest `hidden`, and a long context. Compare to the `_ref` function | M1 on |
| `test_kv_cache.py` | Allocator and manager logic with no GPU: allocate, free, exhaustion, block tables grow correctly | M4 |
| `test_scheduler.py` | Admission, preemption and queue behavior with a fake model | M4 |
| `test_engine_e2e.py` | Whole engine against `golden.pt` greedy tokens at batch 1, then several concurrent requests giving the same tokens as running each alone | M2 / M4 |

### 15.6 `bench/`

| File | Contents | Needed from |
|---|---|---|
| `kernel_bench.py` | CUDA-event timer (14.7) and one benchmark function per kernel that reports time, GB/s (and percent of 616 GB/s) or TFLOPs (and percent of 53.8), over a few realistic shapes. Writes a result row to a CSV with the commit hash | M1 on |
| `e2e_bench.py` | Runs your engine on a fixed prompt set; reports decode tokens/s at batch 1, time to first token, throughput at batch 1/4/16/64. Fixed input and output lengths, fixed seeds | M2 / M4 |
| `run_hf.py`, `run_vllm.py`, `run_sglang.py` | Same prompt set and metrics through each baseline, fp16, with the flags needed to run on sm_75 recorded in the output | M6 |
| `compare.py` | Reads the result CSVs and prints one comparison table | M6 |

### 15.7 `docs/`

| File | Contents | Needed from |
|---|---|---|
| `docs/profiles/` | Raw `nsys` and `ncu` outputs, plus a short `.md` note per profile saying what was learned | M1 on |
| `docs/porting-notes.md` | Every CUDA-to-HIP difference you hit, the cause and the measured effect | M5 |
| `docs/writeup.md` | Results table versus baselines, roofline plots for key kernels, timeline comparison, explanation of the gaps | M8 |

### 15.8 Suggested order of creating files

1. M0: `.gitignore`, `pyproject.toml`, `LEARNING_LOG.md`, `config.py`, `loader.py`, `ops/_build.py`, `kernels/smoke.cu`, `tests/golden.py`, `models/qwen3_ref.py`, `tests/test_model_logits.py`
2. M1: `include/portability.h`, `include/dtypes.h`, then for each kernel in turn (rmsnorm, qk_norm, rope, kv_cache_write, paged_attn_decode, swiglu): its `.cu`, its `ops/` wrapper with `_ref`, its test, its benchmark
3. M2: `models/base.py`, `models/qwen3.py`, the `layers/` modules, `model_runner.py`, `sampler.py`, `engine.py`, `tests/test_engine_e2e.py`, `bench/e2e_bench.py`
4. M3 onward: `flash_attn_prefill.cu`, then `kv_cache.py` and `scheduler.py` with their tests, and so on down the milestone list