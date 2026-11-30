# 03. ZeRO and FSDP: sharding the model states

DP replicates 16 bytes/param on every GPU, which is wasteful: replicas hold *identical* copies. **ZeRO** (Zero Redundancy Optimizer, DeepSpeed) removes the redundancy by partitioning the model states across the $R$ data-parallel ranks while keeping the data-parallel programming model. **FSDP** (Fully Sharded Data Parallel, PyTorch) is the same idea as ZeRO-3.

## 1. The three stages

With $\Psi$ parameters, $R$ ranks, and mixed-precision Adam ($K=12$ bytes of optimizer state per param: master $4$ + $m$ 4 + $v$ 4):

| Stage | What is sharded | Per-GPU model-state memory | Typical name |
|---|---|---|---|
| DP (baseline) | nothing | $(2+2+K)\Psi=16\Psi$ | DDP |
| **ZeRO-1** | optimizer states | $2\Psi+2\Psi+\dfrac{K\Psi}{R}$ | DeepSpeed stage 1 |
| **ZeRO-2** | + gradients | $2\Psi+\dfrac{(2+K)\Psi}{R}$ | FSDP `SHARD_GRAD_OP` |
| **ZeRO-3** | + parameters | $\dfrac{(2+2+K)\Psi}{R}=\dfrac{16\Psi}{R}$ | FSDP `FULL_SHARD` |

Example: 70B parameters on $R=64$ GPUs.
- DP: $1.12$ TB per GPU, which is impossible.
- ZeRO-1: $140+140+\tfrac{840}{64}\approx 293$ GB. Still too big.
- ZeRO-2: $140+\tfrac{980}{64}\approx 155$ GB. Still too big.
- **ZeRO-3: $\tfrac{1120}{64}\approx 17.5$ GB.** It fits, with room for activations.

## 2. How each stage works

### ZeRO-1 (shard optimizer states)
- Every rank still runs forward and backward with full bf16 params and full grads.
- Gradients are **reduce-scattered**, so rank $r$ gets the averaged gradient *only for its shard* of the parameters.
- Rank $r$ updates only its shard (it holds master weights, $m$ and $v$ for that shard).
- Updated bf16 shards are **all-gathered** so every rank has the full new parameters.
- Communication per step: reduce-scatter + all-gather $=$ same as one all-reduce. **No extra communication versus DDP**, but optimizer memory drops by $R$. This is the best bang for the buck, and it is used even in giant runs (for example DeepSeek-V3 used ZeRO-1-style DP *(as I recall)*).

### ZeRO-2 (also shard gradients)
- Same as above, but gradients are freed as soon as they've been reduce-scattered, so each rank only keeps its shard. Same communication as DDP.
- With gradient accumulation, each micro-batch needs its own reduce-scatter (or accumulate sharded grads), so communication rises by the accumulation factor, which is a practical downside.

### ZeRO-3 / FSDP (also shard parameters)
Parameters live as shards. Before using a layer, **all-gather** its full weights, use them, and **free them immediately**:

```
forward layer i :  all-gather W_i  →  compute  →  free W_i (keep only own shard)
backward layer i:  all-gather W_i  →  compute grads  →  free W_i
                   reduce-scatter grad_i  → each rank keeps its gradient shard
optimizer: each rank updates its own shard (no extra comm)
```

- Communication per step: all-gather (forward) + all-gather (backward) + reduce-scatter $\approx 3\Psi$ elements, which is **1.5× DDP's** $2\Psi$.
- It is only practical because of **prefetching and overlap**: while layer $i$ computes, layer $i{+}1$'s all-gather is already in flight. Peak memory holds only a couple of layers' full weights at once.

## 3. FSDP in PyTorch

- **Wrapping unit:** each transformer block is wrapped separately, so only one block's full parameters materialise at a time. Wrapping the whole model as one unit defeats the purpose.
- **FSDP2 (`fully_shard`)** (newer API): per-parameter sharding on `DTensor`, composable with TP via device meshes, simpler mixed precision (`MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)`), better memory and communication behaviour than FSDP1's flat-parameter design.

```python
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy

mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
for block in model.layers:
    fully_shard(block, mp_policy=mp)      # shard each block
fully_shard(model, mp_policy=mp)          # then the root (embeddings, lm_head)
```

- **Prefetch controls:** forward and backward prefetch limit how far ahead all-gathers are issued (rate limiting prevents memory spikes).
- **Resharding after forward:** freeing the full params after forward (needing a second all-gather in backward) saves memory. Keeping them (`reshard_after_forward=False`) saves comm. Common compromise: keep the *last* block unsharded.

## 4. Hybrid sharding (HSDP / ZeRO++ / MiCS)

Sharding over **all** $R$ GPUs means every all-gather crosses the slow inter-node network. Instead:

- **Shard within a group** (for example one node of 8 GPUs over NVLink), and **replicate across groups** (DDP across nodes).
- All-gathers stay on fast links. Only the gradient all-reduce crosses nodes, and it is of a $1/8$-sized shard.
- Memory cost: states shrink by 8, not $R$. Fine if that's enough.
- **ZeRO++:** quantizes the all-gathered weights (qwZ) and the gradients (qgZ) to int8 or int4 and keeps a secondary shard in-node (hpZ) to cut cross-node traffic.

## 5. ZeRO-Offload and ZeRO-Infinity

Push optimizer states (and optionally params and activations) to **CPU RAM or NVMe**. Fits huge models on few GPUs (fine-tuning a 13B model on a single GPU) at a large throughput cost, because the CPU does the Adam step and PCIe bandwidth is the limit. Useful for hobbyist or small-lab fine-tuning, not for frontier pretraining.

## 6. ZeRO/FSDP vs model parallelism

| | ZeRO-3 / FSDP | TP / PP |
|---|---|---|
| Model code changes | none (wraps modules) | needs the model to be written or converted for it |
| Comm volume | $\approx3\Psi$ per step, independent of batch | TP: per layer $\propto b\,s\,h$. PP: per boundary $\propto b\,s\,h$ |
| Scales with | parameters (weights get re-gathered every step even for tiny batches) | activations |
| Overlap | easy to prefetch | TP is hard to hide, PP has bubbles |
| Sweet spot | up to ~hundreds of GPUs and tens of B params, ideal for fine-tuning | the largest models and many GPUs |

Because all-gather cost doesn't depend on batch, FSDP needs **enough compute per step (large micro-batch or sequence) to hide the all-gather**. At small per-GPU batch it becomes communication-bound. At very large scale (thousands of GPUs) the sharded all-gathers span too many ranks, so HSDP or combining with TP/PP is used.

## 7. Practical gotchas

- **Checkpointing:** states are sharded, so use sharded or distributed checkpoints (`torch.distributed.checkpoint`) that can **reshard on load** to a different GPU count (see 12).
- **Tied embeddings / shared parameters** across wrapped units need care.
- **Gradient clipping** needs a global norm: each rank computes its shard's squared norm, then **all-reduce**, then scale.
- **Mixed precision:** all-gather in bf16 (half the traffic), reduce-scatter in fp32 for accuracy when memory allows.
- **Frozen parameters** (LoRA) with FSDP need uniform `requires_grad` within a flat group (FSDP1) or per-parameter handling (FSDP2).
- **torch.compile + FSDP** works best per block.
- Memory fragmentation: set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
