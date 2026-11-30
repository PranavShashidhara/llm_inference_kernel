# 13. Glossary (inference)

| Term | Meaning |
|---|---|
| **All-reduce** | collective that sums a tensor across ranks and gives every rank the result |
| **All-to-all** | every rank sends a different chunk to every other rank (MoE dispatch) |
| **Arithmetic intensity (AI)** | FLOPs per byte moved from memory |
| **AWQ / GPTQ** | 4-bit weight post-training quantization methods |
| **Batch-invariant kernel** | kernel whose per-row output doesn't depend on batch composition (for determinism) |
| **Beam search** | keep top-$b$ partial hypotheses by score |
| **Block table** | per-sequence map from logical KV blocks to physical blocks |
| **Chunked prefill** | split a long prompt into pieces mixed with decode steps |
| **Continuous batching** | add and remove requests every iteration |
| **Copy-on-write (CoW)** | share KV blocks until one sequence needs to modify them |
| **CUDA graph** | recorded kernel sequence replayed with one launch |
| **Decode** | generate one token at a time using the KV cache |
| **Disaggregated serving** | prefill and decode on separate GPU pools |
| **DP / TP / PP / EP / CP** | data / tensor / pipeline / expert / context parallelism |
| **Draft model** | cheap proposer in speculative decoding |
| **EAGLE / Medusa / MTP** | speculative-decoding drafters built from heads on the target |
| **FlashAttention** | tiled, IO-aware exact attention with online softmax |
| **Flash-decoding / split-KV** | parallelise decode attention over the KV length |
| **FP8 (E4M3/E5M2)** | 8-bit floats for weights and activations |
| **Goodput** | request rate meeting the latency SLO |
| **GQA group size $G$** | query heads per KV head |
| **Grouped GEMM** | many differently-sized GEMMs in one launch (MoE) |
| **Gumbel-max** | sampling trick: argmax of logits plus Gumbel noise |
| **HBM** | high-bandwidth memory (GPU DRAM) |
| **ITL / TPOT** | inter-token latency / time per output token |
| **KV cache** | stored keys and values of previous tokens |
| **Logit processor** | transforms logits before sampling (penalties, bias, grammar mask) |
| **Marlin / Machete** | high-performance mixed-precision (W4A16 and similar) GEMM kernels |
| **MLA** | multi-head latent attention (compressed KV) |
| **Memory-bound / compute-bound** | limited by bandwidth / by FLOPs |
| **MXFP4 / NVFP4** | block-scaled 4-bit float formats |
| **NCCL** | NVIDIA collective communication library |
| **NVLink / NVSwitch** | high-bandwidth GPU interconnect |
| **Occupancy** | resident warps per SM versus the maximum |
| **Online softmax** | streaming softmax with running max and sum |
| **PagedAttention** | attention over non-contiguous KV blocks |
| **Prefill** | process the whole prompt in parallel, filling the KV cache |
| **Prefix caching** | reuse KV of identical prompt prefixes |
| **Preemption** | evict a running request's KV under memory pressure |
| **RadixAttention** | prefix cache stored as a radix tree (SGLang) |
| **Ridge point** | AI where a kernel switches from memory- to compute-bound |
| **Roofline** | performance bound $\min(\text{peak},\ \text{AI}\times\text{BW})$ |
| **Slot mapping** | per-token physical KV write location |
| **SM** | streaming multiprocessor, the GPU's core compute unit |
| **Speculative decoding** | draft then verify multiple tokens per target pass |
| **Tensor core** | matrix-multiply hardware unit |
| **TMA** | Hopper tensor memory accelerator (async bulk copies) |
| **TTFT** | time to first token |
| **Tree attention** | attention mask for verifying a tree of draft candidates |
| **Triton** | Python DSL for writing GPU kernels |
| **Varlen / ragged batch** | packed variable-length sequences (`cu_seqlens`) |
| **Warp** | 32 threads executing in lockstep |
| **Weight-only quantization** | quantize weights, keep activations in fp16 |
| **Wave quantization** | tail inefficiency when tiles don't divide the SM count |
| **WGMMA** | Hopper warpgroup matrix-multiply-accumulate instruction |
