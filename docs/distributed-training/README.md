# Distributed training of LLMs

How a model too big (and a dataset too large) for one GPU is trained across hundreds or thousands of them. This is the training-side companion to [`../inference/`](../inference/README.md) and [`../llm-methods/`](../llm-methods/README.md).

> **Snapshot caveat.** The math and the parallelism ideas are stable. Framework APIs, hardware numbers, and the details of specific training runs (Llama 3, DeepSeek-V3 and so on) come from my training knowledge. Items marked *(as I recall)* or *(approx.)* should be checked against the primary source.

## Reading order

| # | File | Core question |
|---|---|---|
| 01 | [why-and-memory-math](01-why-and-memory-math.md) | Why can't one GPU do it? Memory per parameter, the $6ND$ compute rule. |
| 02 | [data-parallelism](02-data-parallelism.md) | DDP, all-reduce, bucketing, gradient accumulation, effective batch size. |
| 03 | [zero-and-fsdp](03-zero-and-fsdp.md) | Sharding optimizer state, gradients and parameters (ZeRO 1/2/3, FSDP, HSDP). |
| 04 | [tensor-parallelism](04-tensor-parallelism.md) | Megatron column/row splits, sequence parallelism, the communication cost. |
| 05 | [pipeline-parallelism](05-pipeline-parallelism.md) | GPipe, 1F1B, interleaving, zero-bubble, DualPipe, bubble math. |
| 06 | [expert-and-context-parallelism](06-expert-and-context-parallelism.md) | MoE all-to-all, Ring Attention, long-sequence training. |
| 07 | [combining-parallelisms](07-combining-parallelisms.md) | 3D/4D/5D layouts, device meshes, how to choose, real run configurations. |
| 08 | [activation-memory-and-recompute](08-activation-memory-and-recompute.md) | Activation memory formula, checkpointing, selective recompute, offload. |
| 09 | [mixed-precision-and-fp8](09-mixed-precision-and-fp8.md) | BF16/FP16, loss scaling, master weights, FP8 and FP4 training. |
| 10 | [communication](10-communication.md) | Collectives, ring and tree algorithms, topologies, overlap, NCCL. |
| 11 | [optimizers-and-large-batch](11-optimizers-and-large-batch.md) | AdamW, Muon, LR scaling, warmup, schedules, critical batch size. |
| 12 | [reliability-and-checkpointing](12-reliability-and-checkpointing.md) | Failures at scale, checkpointing, loss spikes, silent corruption, MFU. |
| 13 | [frameworks-and-practice](13-frameworks-and-practice.md) | Megatron-LM, DeepSpeed, FSDP2, torchtitan, JAX; launch code; RL post-training systems. |
| 14 | [worked-numbers](14-worked-numbers.md) | Memory and time estimates for 1.7B, 8B and 405B models. |
| 15 | [glossary](15-glossary.md) | One-line definitions. |

## The six things to remember

1. **Training memory is about 16 bytes per parameter** (mixed-precision Adam), versus 2 bytes at inference. Optimizer state, not weights, is the big cost. Activations come on top.
2. **Training FLOPs $\approx 6\,N\,D$** (params $\times$ tokens). Everything else is about keeping the GPUs busy: **MFU** (model FLOPs utilisation) of about 40 to 55% is a good result.
3. **Each parallelism trades something.** DP and ZeRO trade memory for communication. TP trades latency-critical communication for per-layer splitting. PP trades pipeline bubbles for small communication. EP and CP handle experts and sequence length.
4. **Match the parallelism to the interconnect.** TP inside a node (NVLink), PP and DP across nodes (InfiniBand or Ethernet).
5. **Hide communication behind compute** (overlap). Unhidden all-reduce is the main efficiency killer.
6. **At scale, failures are routine.** Fast checkpointing and automatic restarts are part of the design, not an afterthought.

## How it connects to the other folders

| Topic here | Related there |
|---|---|
| TP / PP / EP / CP | [`../inference/09-parallelism.md`](../inference/09-parallelism.md) is the same ideas without a backward pass |
| MoE and expert balance | [`../llm-methods/05-mixture-of-experts.md`](../llm-methods/05-mixture-of-experts.md) |
| Training recipe (data, optimizers, RL) | [`../llm-methods/07-training-pipeline.md`](../llm-methods/07-training-pipeline.md) |
| Number formats | [`../inference/06-quantization.md`](../inference/06-quantization.md) |
| Forward-pass math | [`../qwen3-ref-forward-math.md`](../qwen3-ref-forward-math.md) |
