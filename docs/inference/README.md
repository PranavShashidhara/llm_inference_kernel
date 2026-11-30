# LLM inference concepts

How a trained model is actually *run*: what makes it slow, and the techniques that make it fast. This is the folder most relevant to the kernels in this repo.

> **Snapshot caveat.** Concepts and math here are stable. Specific engine features, hardware numbers and version claims change quickly, so verify them against current docs. Hardware figures are round numbers for intuition, not spec-sheet values.

## Reading order

| # | File | Core question |
|---|---|---|
| 01 | [prefill-vs-decode](01-prefill-vs-decode.md) | Why are the two phases so different? Roofline, arithmetic intensity, compute vs memory bound. |
| 02 | [kv-cache](02-kv-cache.md) | What is cached, how big is it, how is it managed and shrunk? |
| 03 | [batching-and-scheduling](03-batching-and-scheduling.md) | Static vs continuous batching, chunked prefill, preemption, disaggregation. |
| 04 | [paged-attention-and-prefix-caching](04-paged-attention-and-prefix-caching.md) | vLLM-style paged memory, block tables, prefix and radix caching. |
| 05 | [attention-kernels](05-attention-kernels.md) | FlashAttention, online softmax, flash-decoding, MLA kernels. |
| 06 | [quantization](06-quantization.md) | INT8, FP8, INT4, GPTQ, AWQ, GGUF, FP4, KV-cache quantization. |
| 07 | [speculative-decoding](07-speculative-decoding.md) | Draft-and-verify, acceptance math, Medusa, EAGLE, MTP. |
| 08 | [sampling-and-decoding](08-sampling-and-decoding.md) | Greedy, temperature, top-k/p, min-p, penalties, beam, structured outputs. |
| 09 | [parallelism](09-parallelism.md) | Tensor, pipeline, expert, data, sequence and context parallel; collectives. |
| 10 | [gpu-and-kernel-optimization](10-gpu-and-kernel-optimization.md) | GPU memory hierarchy, tiling, tensor cores, fusion, CUDA graphs, Triton. |
| 11 | [serving-systems-and-metrics](11-serving-systems-and-metrics.md) | TTFT, TPOT, throughput, goodput, engines and how to benchmark. |
| 12 | [worked-numbers-qwen3-1.7b](12-worked-numbers-qwen3-1.7b.md) | Concrete memory, FLOP and bandwidth arithmetic for the repo's model. |
| 13 | [glossary](13-glossary.md) | One-line definitions. |

## The five things to remember

1. **Prefill is compute-bound, decode is memory-bandwidth-bound.** Nearly every optimisation targets one of the two.
2. **Decode reads all the weights (and the KV cache) to produce one token.** Speed $\approx$ bandwidth / bytes read. So: quantize, batch, speculate, and shrink the KV.
3. **The KV cache is the scarce resource.** It sets how many concurrent requests fit, so memory management (paging, prefix sharing, quantization, MLA/GQA) is throughput.
4. **Batching is the main lever for throughput**, since it amortises weight reads. Continuous batching makes that practical.
5. **Fuse and avoid HBM round-trips.** FlashAttention, fused norms, and fused MLP epilogues all exist to keep intermediates in on-chip memory.

## Mapping to this repo

| Concept | Where it shows up |
|---|---|
| Prefill vs decode, KV cache | `python/tinyinfer/models/qwen3_ref.py` (`forward`, `generate`, the `cache` dict) |
| Math of each op | [`../qwen3-ref-forward-math.md`](../qwen3-ref-forward-math.md) |
| Model recipe background | [`../llm-methods/`](../llm-methods/README.md) |
| Compiler and lowering of these ops | [`../compiler/`](../compiler/README.md) |
