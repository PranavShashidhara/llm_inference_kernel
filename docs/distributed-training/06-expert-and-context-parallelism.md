# 06. Expert parallelism and context parallelism

Two parallelism axes that exist because of specific model features: **MoE experts** and **very long sequences**.

# Part A. Expert parallelism (EP)

Background on MoE: [`../llm-methods/05-mixture-of-experts.md`](../llm-methods/05-mixture-of-experts.md).

## 1. Idea

An MoE layer has $E$ experts but each token uses only top-$k$. Place **different experts on different GPUs** ($E/e$ experts per GPU for EP degree $e$). Parameters, gradients and optimizer states for experts are then *not replicated* across the EP group.

## 2. The dataflow of one MoE layer

```
tokens on each GPU (from attention, DP- or TP-sharded)
   ↓ router: scores → top-k expert ids + gate weights
   ↓ permute: group tokens by destination expert/GPU
   ↓ ALL-TO-ALL (dispatch): send each token to the GPU(s) holding its experts
   ↓ local expert FFNs (grouped GEMM over the tokens received)
   ↓ ALL-TO-ALL (combine): return results to the originating GPU
   ↓ un-permute, weight by gates, sum over the k experts
```

Backward mirrors it: all-to-all of gradients in the reverse direction (2 more all-to-alls). So **4 all-to-alls per MoE layer per step**.

## 3. Communication cost

Per all-to-all each token's hidden vector ($h$ elements) travels to up to $k$ experts. Volume per GPU is about $T_{loc}\cdot k\cdot h\cdot b$ bytes ($T_{loc}$ = local tokens), a fraction $(e-1)/e$ of which leaves the GPU. With $k=8$ (DeepSeek-V3, Qwen3-MoE) this is large, so:

- **Limit the destinations per token.** DeepSeek-V3 uses *node-limited routing*: each token goes to at most $M$ nodes (4 in V3), and tokens fan out to the experts *inside* a node over NVLink, so inter-node IB traffic is bounded.
- **Lower-precision dispatch:** dispatch in FP8, combine in bf16 (halves the volume).
- **Custom all-to-all kernels** (DeepEP, Megatron's flex dispatcher) that use NVLink and RDMA directly, with **SM-count control**, so comm uses few SMs and the rest compute.

## 4. Load imbalance

The step finishes when the **most loaded expert GPU** is done. Imbalance directly costs throughput.

- Training-time balancing losses or bias updates (see MoE file) keep expert load roughly uniform.
- **Capacity factor and token dropping** (older MoE: Switch, GShard) cap tokens per expert and drop overflow. Modern training is mostly **dropless**, using variable-size grouped GEMMs.
- **Redundant or replicated hot experts** (in serving, and in some training systems).
- **Sequence-level vs batch-level balance** matters for specialisation (Qwen3 uses global-batch balancing).

## 5. Overlapping all-to-all with compute

Since all-to-all is on the critical path:
- **Shared experts** and dense branches run while dispatch is in flight.
- **Micro-batch interleaving / DualPipe:** while micro-batch A is in its all-to-all, micro-batch B runs attention or expert compute (DeepSeek-V3's DualPipe makes this a design goal, see 05).
- **Chunked MoE:** split the token set into chunks, so chunk $i$'s combine overlaps chunk $i{+}1$'s expert GEMM.

## 6. How EP composes with the others

| Component | Typical sharding |
|---|---|
| Attention and dense layers | DP (+ TP maybe) over all GPUs |
| Experts | EP across a group, then DP over replicas of that group ("expert data parallel") |
| Optimizer | ZeRO-1 across the relevant DP group (expert params and dense params have *different* DP groups, so the gradient sync groups differ) |

**Different process groups for expert and non-expert parameters** is a key implementation detail: expert grads are averaged over the *expert-DP* group, while dense grads are averaged over the full DP group.

DeepSeek-V3's recipe *(as I recall)*: PP 16 stages, EP 64 across 8 nodes, no TP, ZeRO-1 DP, FP8 compute, with DualPipe to hide the all-to-all.

## 7. EP + TP inside experts ("ETP")

If a single expert is too big or the EP degree can't be raised past $E$, you can additionally apply TP *inside* each expert (expert tensor parallel). It adds all-reduces inside the expert FFN. In general prefer **more EP, less ETP**.

## 8. Memory and the dense-vs-expert asymmetry

Total parameters are dominated by experts, while FLOPs are set by active parameters. So an MoE has a **high memory-to-FLOPs ratio**. EP spreads the memory, and communication ($4\times$ all-to-all per layer) is the price. Training efficiency (MFU) on MoE is usually lower than on dense models of equal active size, because of all-to-all, imbalance and small grouped GEMMs.

---

# Part B. Context parallelism (CP) and long-sequence training

## 9. Why

Activation memory grows with sequence length $s$ (linearly for most ops, quadratically for naive attention scores, which FlashAttention removes). Training at 128k to 1M tokens exceeds one GPU even with recompute. CP shards the **sequence dimension** across GPUs for the *whole* layer (not only the norm/dropout regions as in SP).

## 10. What is easy and what is hard

- **Per-token ops** (MLP, projections, norms, RoPE with correct position offsets) are embarrassingly parallel across sequence shards.
- **Attention** is the hard one: each query needs all earlier keys and values, which live on other GPUs.

## 11. Ring Attention / ring-style CP

Split $Q,K,V$ into $c$ chunks along the sequence, one per GPU. GPU $i$ keeps its $Q_i$ and **passes K/V chunks around a ring**:

```
for step in range(c):
    compute partial attention of Q_i against the K/V chunk currently held   (online softmax stats)
    send K/V chunk to the next GPU, receive the previous one (overlapped with the compute above)
merge partials with the online-softmax rescaling → exact attention
```

- Exact (same online-softmax merge as FlashAttention, see `../inference/05-attention-kernels.md`).
- Communication $\approx$ the whole K/V once per layer, but **overlapped** with the per-chunk attention compute (compute per chunk $\propto s^2/c^2$ dominates comm $\propto s/c$ once chunks are large enough).
- Backward is a similar ring (passing K, V and accumulating dK, dV).

## 12. Causal load balancing

With a causal mask, GPU holding the *first* chunk has little work (only attends to itself), while the last has the most. **Striped / zig-zag partitioning:** give each GPU two chunks, one from the start and one from the end (chunk $i$ and chunk $2c-1-i$), so work is balanced. Used in Llama 3's long-context training and in Megatron CP *(as I recall)*.

## 13. Variants

| Method | How | Notes |
|---|---|---|
| **Ring Attention** | pass K/V in a ring, overlapped | exact, any head count |
| **DeepSpeed Ulysses** | all-to-all to switch from sequence-sharded to **head-sharded** before attention, and back after | simple, fast, but parallel degree $\le$ number of (KV) heads |
| **USP / hybrid (Ulysses × Ring)** | Ulysses within a node, Ring across nodes | combines both limits |
| **All-gather KV (Llama 3 style)** | all-gather K and V (small, thanks to GQA) then compute local attention | simple. GQA makes K/V small enough that it is acceptable |
| **Pass-KV vs pass-Q** | choose to circulate the smaller of Q or KV | useful in prefill and decode variants |

## 14. Interaction with the rest

- CP shards **all** activations along $s$, so activation memory falls by $c$ for the entire block.
- CP ranks hold the **same parameters**, so they behave like extra data-parallel ranks for the *gradient* all-reduce (gradients are summed across CP ranks too). Often the CP and DP groups are merged for ZeRO/FSDP sharding.
- Typically $c$ is 1 during most of pretraining (short context) and raised in a **long-context extension stage** (for example Llama 3 raised from 8k to 128k at the end of pretraining).
- Position ids and masks must account for each shard's global offset (RoPE!). Packed documents need per-document masks across shard boundaries.

## 15. Alternatives for long sequences

- **Activation recompute + offload** to push more tokens per GPU.
- **Chunked loss / fused linear-cross-entropy:** never materialise the $[s, V]$ logits (at $s=128$k, $V=152$k, fp32 that is about 78 GB). Compute the loss in chunks and recompute the logits in backward.
- **Sequence packing** and variable-length attention to avoid padding waste.
- **Sparse / linear attention variants** reduce the quadratic term at the architecture level (see `../llm-methods/02` and `06`).
