# 10. GPU architecture and kernel optimisation

The mechanics behind "why is this op slow", for writing and tuning kernels.

## 1. The GPU in one page

```
GPU
 ├─ HBM (global memory): 16–192 GB, ~1–8 TB/s, ~hundreds of ns latency
 ├─ L2 cache: tens of MB, shared by all SMs
 └─ many SMs (streaming multiprocessors), e.g. 108 on A100, 132 on H100
      ├─ registers (~256 KB per SM), fastest
      ├─ shared memory / L1 (~100–230 KB per SM), software-managed, ~20–30 cycle latency
      ├─ tensor cores (matrix-multiply units)
      ├─ CUDA cores (scalar FP/INT ALUs), SFUs (exp, rsqrt, ...)
      └─ warp schedulers
```

- **Thread** is the unit of code, a **warp** is 32 threads executing in lockstep (SIMT), a **thread block (CTA)** is up to 1024 threads on one SM sharing shared memory, and a **grid** is all blocks of a launch. (Hopper adds **thread-block clusters** with distributed shared memory.)
- **Occupancy:** the number of resident warps per SM. More warps hide memory latency, but they compete for registers and shared memory.
- **Memory-bound** vs **compute-bound** applies per kernel (see roofline in 01). Most LLM ops except big GEMMs are memory-bound.

## 2. Memory access rules

- **Coalescing:** the 32 threads of a warp should access consecutive addresses, so the hardware merges them into few 32/128-byte transactions. Strided access wastes bandwidth.
- **Vectorised loads** (`float4`, 128-bit) fetch more per instruction.
- **Shared-memory bank conflicts:** 32 banks, so threads hitting the same bank (different addresses) serialise. Fix by padding or swizzling.
- **Alignment** of pointers to 16 bytes.
- **Async copies:** `cp.async` (Ampere) and **TMA** (Hopper) move global to shared without using registers or threads, enabling overlap with compute.
- **Register spilling** to local memory kills performance. Watch `-Xptxas -v` output.

## 3. GEMM: the workhorse

Output tile $C_{ij}$ ($M_t\times N_t$) per thread block. Loop over $K$ in chunks:

```
for k0 in range(0, K, Kt):
    load A[i, k0:k0+Kt] and B[k0:k0+Kt, j] into shared memory (double-buffered)
    MMA: acc += A_tile @ B_tile      (tensor cores, fp32 accumulate)
write acc (+ fused epilogue) to C
```

- **Tensor cores** do small matrix multiplies per instruction (`mma.sync` on Ampere, warpgroup `wgmma` on Hopper, `tcgen05` on Blackwell) at 10 to 20× the throughput of CUDA cores. Shapes and dtypes are restricted (fp16, bf16, tf32, fp8, int8, fp4).
- **Tile-size selection**, **split-K** (when $M,N$ are small but $K$ is large, use more blocks), **stream-K**, **swizzled/persistent scheduling** (for L2 locality and tail effects).
- **Wave quantization:** if the number of tiles isn't a multiple of the SM count, the last "wave" runs partly empty (wasteful).
- **Skinny GEMM / GEMV at decode** ($M=B$ small): memory-bound, so use kernels tuned for **weight streaming** (split-K, many blocks reading $W$ at full bandwidth, small $M$ tile with padding to the MMA minimum of 16).
- Libraries: **cuBLAS/cuBLASLt**, **CUTLASS/CuTe**, **Triton**, **DeepGEMM** (FP8), **Marlin** (W4A16), hipBLASLt (AMD).

## 4. Fusion: avoid round-trips through HBM

Each separate elementwise kernel reads and writes the full tensor in HBM. Fusing keeps intermediates in registers.

| Fused op | Replaces |
|---|---|
| RMSNorm (+ residual add, + quant) | square, mean, rsqrt, mul, mul, add |
| RoPE (+ KV write to cache) | split, mul, cat, scatter |
| SiLU-and-mul | silu, mul |
| QKV projection as one GEMM | three GEMMs (concatenate $W_q;W_k;W_v$) |
| Gate-up as one GEMM | two GEMMs |
| GEMM epilogues | bias, activation, residual add, dequant scale, FP8 quant of output |
| FlashAttention | matmul, scale, mask, softmax, matmul |
| Sampling | softmax, top-k, top-p, multinomial |
| Fused MoE | route, sort, grouped GEMM, weighted combine |

Typical decoder layer after fusion: about 6 to 10 kernels instead of about 30.

## 5. Launch overhead and CUDA graphs

Decode kernels run for microseconds, while a CPU launch costs about 5 to 10 µs each. With hundreds of kernels per step, the **GPU idles between launches** (CPU-bound).

- **CUDA graphs:** record a sequence of kernel launches once, then replay with a single launch. This removes CPU overhead and often gives 1.2 to 2× at small batch.
- Requirements: **static shapes and static memory addresses**. Engines capture graphs for a set of padded batch sizes (1, 2, 4, 8, ...) and copy inputs into fixed buffers. Dynamic ops (varying sequence lengths) are handled inside kernels via device-side metadata tensors.
- `torch.compile(mode="reduce-overhead")` or `max-autotune` can use graphs and generate fused Triton kernels.
- **Programmatic Dependent Launch (PDL)** and persistent / megakernels: overlap the tail of one kernel with the prologue of the next, or fuse the whole layer or model into one persistent kernel to remove launch gaps entirely (an active research and engineering area).

## 6. Overlap

- **Streams:** run independent work concurrently (for example the shared expert and routed experts, or comms and compute).
- **Compute-communication overlap:** split a GEMM and all-reduce into chunks, so chunk $i$'s communication overlaps chunk $i{+}1$'s compute.
- **CPU-GPU overlap:** async scheduling, with the CPU preparing step $n{+}1$ metadata while the GPU runs step $n$.

## 7. Writing kernels: tools

| Tool | Level | Notes |
|---|---|---|
| **PyTorch ops / `torch.compile`** | high | quick, decent fusion for elementwise |
| **Triton** | block-level Python DSL | you write per-block tile ops. The compiler handles thread mapping, shared memory and some pipelining. Great productivity, near-peak for many kernels. Used heavily in vLLM, SGLang and FlashAttention variants. |
| **CUDA C++** | thread-level | full control, most work |
| **CUTLASS / CuTe** | C++ templates | high-performance GEMM and attention building blocks, with layout algebra |
| **ThunderKittens, TileLang, CuTe DSL, cuTile, Mojo, Pallas (TPU)** | newer tile-based DSLs | rising for Hopper and Blackwell features |
| **PTX / SASS** | assembly | last-mile tuning |

## 8. Profiling workflow

1. **Measure end-to-end** (tokens/s, latency) and compare to the **roofline estimate** (see the numbers in 12).
2. **Nsight Systems** (`nsys`): the timeline shows gaps (CPU-bound), kernel durations, and memcpy.
3. **Nsight Compute** (`ncu`): per-kernel metrics: achieved bandwidth (% of peak), SM throughput, occupancy, stall reasons, memory-chart, and roofline plot.
4. **PyTorch profiler** and `torch.cuda.Event` timing. Remember `torch.cuda.synchronize()` before reading the clock, and warm up first.
5. Ask for each kernel: is it near the bandwidth or compute roof? If no, why (uncoalesced, low occupancy, bank conflicts, launch-bound)?

## 9. Numerics and correctness

- Accumulate in fp32 (tensor cores do this), and reduce norms, softmax and sums in fp32.
- Non-associativity: different tile or split orders give slightly different results, so compare with **tolerances** (for example `atol=1e-2, rtol=1e-2` in fp16) and track top-1 agreement and logit KL against the reference.
- Test shapes: non-multiples of tile sizes, $S=1$, $S<T$, odd head counts, large values (overflow), and all-masked rows.
- Test per-op first (RMSNorm, RoPE, attention, MLP), then per-layer, then full model (the repo's `hidden` dict is for this).

## 10. Hardware generations at a glance

| Gen | Arch | Notable features for LLMs |
|---|---|---|
| V100 | Volta | first tensor cores (fp16) |
| A100 | Ampere | bf16, TF32, `cp.async`, structured sparsity, MIG |
| L4 / L40S / RTX 40 | Ada | FP8 tensor cores |
| H100 / H200 | Hopper | FP8, TMA, wgmma, clusters, Transformer Engine, HBM3 (H200: HBM3e 141 GB) |
| B200 / GB200 | Blackwell | FP4 / FP6, 5th-gen tensor cores, tensor memory (TMEM), NVLink 5, NVL72 racks |
| AMD MI300X / MI325X / MI355X | CDNA3/4 | large HBM (192 to 288 GB), ROCm, FP8 (and FP4 on MI355) |
| TPU v5e/v5p/Trillium/Ironwood | Google | systolic arrays, XLA / JAX / Pallas |
| Apple M-series | | unified memory, Metal / MLX |

*(Specs approximate. Check vendor datasheets.)*
