# 09. Parallelism for inference

Needed when a model doesn't fit on one GPU, or to cut latency, or to raise throughput.

## 1. Why parallelise

- **Memory:** 70B in fp16 is about 140 GB, so it needs at least 2 to 4 GPUs (plus KV).
- **Latency:** splitting a layer across GPUs cuts per-token weight-read time (each GPU reads $1/N$ of the weights).
- **Throughput:** replicate or shard to serve more requests.

## 2. Data parallelism (DP)

Independent replicas, each holding the full model, with a load balancer in front. No communication in the forward pass. Linear throughput scaling, but needs the model to fit on one device (or one TP group). For MoE, **DP attention + EP experts** is a modern combination (see below).

## 3. Tensor parallelism (TP) (Megatron-style)

Split individual matrices across $N$ GPUs.

**MLP:** split $W_{gate},W_{up}$ by **columns** (output dim), and $W_{down}$ by **rows** (input dim).

```
x ──(replicated)──▶ [Wg_1|Wu_1] → act → Wd_1 ─┐
                    [Wg_2|Wu_2] → act → Wd_2 ─┼─ all-reduce(sum) ─▶ y
                    ...                        ┘
```

No communication between the column-split and row-split matmuls. One **all-reduce** at the end.

**Attention:** split by **heads**: each GPU owns $H/N$ query heads and $H_{kv}/N$ KV heads. $W_o$ is row-split, so one **all-reduce** after it.

So **2 all-reduces per layer** (one after attention, one after MLP). Fused variants use reduce-scatter and all-gather (with sequence parallelism).

- The KV cache is sharded by heads too (each GPU stores its heads' KV).
- **Constraint:** $N$ must divide $H_{kv}$. When $N>H_{kv}$ KV heads are **replicated** across GPUs (wasting memory). For example, Qwen3-1.7B with $H_{kv}=8$ supports TP $\le 8$ cleanly. MLA has a single latent, so TP replicates KV, and DP-attention is preferred.
- Cost: communication volume per all-reduce is about $2\cdot B\cdot d\cdot b\cdot\tfrac{N-1}{N}$ bytes per layer-sublayer. Needs a **fast interconnect** (NVLink about 450 to 900 GB/s) because the all-reduce sits on the critical path every layer. TP over PCIe is slow.
- Latency win scales sub-linearly (comm overhead), with typical TP is 2, 4 or 8, within a node.
- Mitigations: custom all-reduce kernels (NCCL alternatives, one-shot and two-shot), overlap with compute, symmetric memory and NVSwitch SHARP in-network reduction.

## 4. Pipeline parallelism (PP)

Split **layers** into stages across GPUs or nodes. Activations pass between stages via point-to-point sends.

- Communication is small (just activations once per stage boundary), so it suits **cross-node** links.
- **Bubbles:** with one request, only one stage is busy. Fix by keeping multiple micro-batches in flight. In continuous-batching engines, different batches occupy different stages.
- It doesn't reduce single-token latency, since the token still traverses all layers. It adds per-stage latency. It enables fitting huge models, and it needs load-balanced stages.

## 5. Expert parallelism (EP) for MoE

Place different **experts** on different GPUs. Per MoE layer:

```
router → all-to-all DISPATCH (tokens go to GPUs holding their experts)
       → local expert GEMMs (grouped GEMM)
       → all-to-all COMBINE (results return and are weighted-summed)
```

- Communication volume scales with tokens $\times$ top-$k$ $\times$ $d$.
- **Load imbalance:** a hot expert slows everyone (stragglers), so replicate hot experts (EPLB), or use redundant experts.
- DeepSeek-V3-style serving: large EP (dozens of GPUs), custom all-to-all kernels (DeepEP) with RDMA and **communication and compute overlap** ("dual-batch overlap") to hide dispatch and combine latency.
- Often combined: **DP for attention + EP for experts**, so attention (which has little weight to shard, and for MLA a single KV) runs data-parallel and the huge expert weights are spread across all GPUs.

## 6. Sequence and context parallelism

For very long sequences (millions of tokens), the KV and activations exceed one GPU.

- **Sequence parallelism (SP, Megatron):** shard the *non-TP regions* (norms, residual adds) over the sequence dimension, turning all-reduce into reduce-scatter and all-gather. It saves activation memory.
- **Context parallelism (CP) / Ring Attention:** shard the sequence across GPUs for attention. K/V blocks circulate in a ring while each GPU computes attention for its local Q chunk using **online softmax** to merge partial results. Communication overlaps compute. Variants: Ulysses (all-to-all over heads), USP (a combination), "pass-KV" vs "pass-Q" (Meta's inference CP), DCP for decode (shard the KV cache across GPUs during decode).

## 7. Choosing a layout

| Situation | Typical choice |
|---|---|
| Fits on 1 GPU | **DP replicas** (best throughput per GPU) |
| Doesn't fit on 1, within a node (NVLink) | **TP** (2, 4 or 8) |
| Doesn't fit in a node | **TP in-node + PP across nodes** |
| Large MoE | **EP** (plus DP attention), possibly with TP for dense parts |
| Very long context | add **CP** |
| Prefill and decode have different needs | disaggregate with different parallelism per pool (see 03) |

## 8. Collectives cheat-sheet

| Op | Result | Used for |
|---|---|---|
| all-reduce | every rank gets the sum | TP |
| reduce-scatter | sum, each rank gets a shard | TP with SP |
| all-gather | every rank gets the concatenation | TP with SP, CP |
| all-to-all | rank $i$ sends chunk $j$ to rank $j$ | EP, Ulysses |
| send/recv (P2P) | point to point | PP, KV transfer in disaggregation |
| broadcast | one to all | weights, inputs |

Ring all-reduce time $\approx 2\tfrac{N-1}{N}\cdot\tfrac{\text{bytes}}{\text{link BW}}$ + latency terms, and small messages at decode are **latency-bound**, not bandwidth-bound.

## 9. Interconnects (rough)

| Link | Bandwidth (per GPU, one direction, approx.) | Scope |
|---|---|---|
| PCIe 4/5 x16 | about 32 / 64 GB/s | host to GPU, cheap multi-GPU |
| NVLink (A100 / H100) | about 300 / 450 GB/s | within a node (NVSwitch) |
| NVLink Switch (GB200 NVL72) | similar per-GPU, but across 72 GPUs | rack-scale |
| InfiniBand NDR | about 50 GB/s (400 Gb/s) | between nodes |

Consumer GPUs (4090) have no NVLink, so TP over PCIe is inefficient and DP or PP is preferred there.

## 10. Practical gotchas

- All ranks must run **identical shapes** and step order, or NCCL deadlocks.
- Sampling must be consistent: broadcast the sampled token (or use the same seed on all ranks).
- Weight loading shards checkpoints, so fused QKV or gate-up weights must be split in the right interleaving.
- Quantized weights need group sizes that divide the shard size.
- CUDA graphs and NCCL: capture needs care (custom all-reduce in graph-friendly form).
