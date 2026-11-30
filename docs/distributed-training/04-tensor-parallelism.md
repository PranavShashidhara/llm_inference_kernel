# 04. Tensor parallelism (TP)

Split **individual weight matrices** across $t$ GPUs, so each computes part of every layer. Introduced for Transformers by **Megatron-LM**. The inference version is in [`../inference/09-parallelism.md`](../inference/09-parallelism.md). This file adds the **backward pass** and sequence parallelism.

## 1. The two basic splits

For $Y = XA$:

- **Column-parallel:** $A=[A_1\ A_2]$ (split output columns). Each GPU computes $Y_i = XA_i$. Input $X$ is replicated, output is sharded: $Y=[Y_1\ Y_2]$.
- **Row-parallel:** $A=\begin{bmatrix}A_1\\A_2\end{bmatrix}$ (split input rows), and $X=[X_1\ X_2]$ is sharded to match. Each GPU computes a partial $Y^{(i)}=X_iA_i$, and the result needs a **sum** across GPUs: $Y=\sum_i Y^{(i)}$ (an all-reduce).

Chain a column-parallel matmul into a row-parallel one and **the intermediate never needs communication**: the column-split output is exactly the shard layout the row-split consumes. That is the trick.

## 2. A Transformer block under TP

**MLP (SwiGLU):** $W_{gate},W_{up}$ column-parallel, $W_{down}$ row-parallel.

$$Y=\Big(\text{SiLU}(XW_g^{(i)})\odot XW_u^{(i)}\Big)W_d^{(i)},\quad \text{then }\ \sum_i Y^{(i)}$$

The elementwise activation works on the shard, since it is per-element.

**Attention:** split by **heads**. $W_q,W_k,W_v$ are column-parallel (each GPU owns $H/t$ query heads and $H_{kv}/t$ KV heads). Attention runs independently per head. $W_o$ is row-parallel, with a sum.

So **one all-reduce after attention and one after the MLP** in the forward pass.

**Embedding / LM head:** split the vocabulary dimension ($V/t$ per GPU). The loss uses a **vocab-parallel cross-entropy** (each GPU computes partial log-sum-exp, then all-reduces scalars per token) so the full $[b,s,V]$ logits tensor is never materialised on one GPU, which saves a lot of memory at $V\approx150$k.

## 3. Forward and backward: the $f$ and $g$ operators

Megatron defines two conjugate communication operators:

| Operator | Forward | Backward |
|---|---|---|
| $f$ (entering a column-parallel region) | identity | **all-reduce** |
| $g$ (leaving a row-parallel region) | **all-reduce** | identity |

Per Transformer layer: 2 all-reduces in the forward pass (attention and MLP) and 2 in the backward pass (the two $f$s), so **4 all-reduces per layer per step**, each of size $b\cdot s\cdot h$ elements.

Why backward needs a sum at $f$: $X$ is replicated, so $\partial\mathcal L/\partial X=\sum_i \partial\mathcal L/\partial Y_i\,A_i^\top$ combines contributions from all shards.

## 4. Communication cost

Per all-reduce of $b\,s\,h$ elements (2 bytes each), ring cost per GPU $\approx 2\tfrac{t-1}{t}\,b\,s\,h\cdot2$ bytes.

Per layer (4 all-reduces) per micro-batch: about $16\tfrac{t-1}{t}\,b\,s\,h$ bytes. For $b\,s=8192$ tokens, $h=8192$, $t=8$: $16\times0.875\times8192\times8192\approx 940$ MB per layer. Compute per layer is about $24\,b\,s\,h^2/t$ FLOPs. The ratio shows why TP **must** run over NVLink (hundreds of GB/s). Over a network (about 50 GB/s) it is communication-bound.

Unlike DP, **TP's communication is on the critical path** (an all-reduce sits between dependent matmuls) and can't simply be overlapped with backward. It is hidden only with tricks (below).

**Rules of thumb:**
- TP degree $\le$ GPUs per NVLink domain (usually 8).
- $t$ must divide the head counts ($H$ and $H_{kv}$) and the hidden and FFN dims.
- Larger $t$ means smaller per-GPU matmuls, so lower arithmetic intensity and worse GPU efficiency, and more comm.

## 5. Sequence parallelism (SP) (Megatron, Korthikanti et al.)

Under plain TP, the regions *between* the TP matmuls (LayerNorm/RMSNorm, dropout, residual adds) are **replicated** on all $t$ GPUs. They do redundant work and hold redundant activations ($s\,b\,h$ each).

**Fix:** shard those regions along the **sequence** dimension. The all-reduce is decomposed into **reduce-scatter + all-gather**:

```
        [norm on S/t tokens]      ← sequence-sharded (SP region)
  all-gather over sequence  →  [column-parallel matmul]   (TP region, full sequence)
        ...row-parallel matmul → reduce-scatter over sequence
        [residual + norm on S/t tokens]   ← SP region
```

- Communication volume is **identical** to the all-reduce version (all-reduce = reduce-scatter + all-gather), so it is free in bytes.
- It divides the activation memory of norms, dropout and residuals by $t$ (see 08).
- Needs `g` and `ḡ` operators: all-gather in forward means reduce-scatter in backward, and vice versa.
- Enabled whenever TP is used in modern stacks. **SP here is not the same as context parallelism** (06), though both shard the sequence.

## 6. Hiding TP communication

- **Async TP / TP communication overlap:** split the matmul into chunks along the sequence or hidden dimension, and overlap chunk $i$'s all-gather or reduce-scatter with chunk $i{-}1$'s matmul (decomposed collective matmul, for example `torch` async-TP, Transformer Engine userbuffers, TE `comm_overlap`).
- **Fused kernels:** all-gather-GEMM and GEMM-reduce-scatter (NVLink-aware, using copy engines or symmetric memory), so there are no extra memory round-trips.
- **Micro-batch interleaving:** run two micro-batches so one's communication overlaps the other's compute (used by some large-scale stacks).

## 7. TP and the attention variants

- **GQA:** KV heads must divide by $t$, otherwise they are **replicated** across ranks (wasting memory and compute on K/V projections). With $H_{kv}=8$, TP $\le8$ is clean.
- **MLA:** a single shared latent, so TP replicates the compressed KV path. DeepSeek avoided TP for training entirely (used PP + EP + ZeRO-1 DP) *(as I recall)*.
- **QK-norm:** per-head, so it shards cleanly by head.
- **MoE experts:** expert-internal TP is possible, but EP (06) is usually preferred.

## 8. TP vs the alternatives

| | TP | FSDP | PP |
|---|---|---|---|
| Splits | each matmul | parameter storage | layers |
| Memory per GPU | weights, grads and optimizer $/t$, activations partly $/t$ | states $/R$ | weights $/p$ |
| Comm | 4 all-reduces per layer, latency-critical | all-gather params | activations at stage boundaries |
| Needs fast links | **yes (NVLink)** | helpful | no |
| Typical degree | 2 to 8 | up to thousands | 2 to 64 |

## 9. Implementation notes

- **Weight init and RNG:** sharded weights must be initialised equivalently to the unsharded model (the same distribution, with per-rank RNG state management). Dropout inside TP regions needs *different* masks per shard, while dropout in replicated regions needs the *same* mask.
- **Fused QKV / gate-up** weight layouts must be sharded per head, not by naive slicing of the concatenated dimension.
- **Checkpoints** should be saved in a TP-degree-agnostic form (or resharded on load).
- **PyTorch native:** `torch.distributed.tensor.parallel` (`ColwiseParallel`, `RowwiseParallel`, `SequenceParallel`) on a `DeviceMesh` using `DTensor`. **Megatron-Core** has the most optimised implementation.
