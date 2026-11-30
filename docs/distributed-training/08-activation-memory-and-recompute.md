# 08. Activation memory and recomputation

After model states (01), **activations** are the other big memory consumer. Backward needs intermediate values from the forward pass, so they must be stored (or recomputed).

## 1. What gets saved

For each layer and each token the forward pass saves inputs to matmuls, normalisations, activation functions, softmax outputs and dropout masks. Activation memory scales with $b\,s\,h\,L$. It does **not** shrink with data parallelism (each replica has its own batch), but it does with TP, SP, CP and PP.

## 2. Per-layer activation memory formula (Korthikanti et al., 2022)

For a standard GPT block in 16-bit with no parallelism ($s$ = sequence, $b$ = micro-batch, $h$ = hidden, $a$ = heads):

$$M_{layer}=s\,b\,h\left(34+5\,\frac{a\,s}{h}\right)\ \text{bytes}$$

- The "34" term: linear-in-$s$ terms (matmul inputs, norm inputs, dropout masks, MLP intermediate at $4h$).
- The $5\,a\,s/h$ term: the **attention score matrices** ($a\,s^2$ per sequence), which are quadratic in $s$ and dominate at long context. **FlashAttention removes this term** (it doesn't store scores, and it recomputes them in backward), leaving only the linear part.

With TP $t$ **and** sequence parallelism, nearly everything divides by $t$:

$$M_{layer}\approx\frac{s\,b\,h}{t}\left(34+5\,\frac{a\,s}{h}\right)$$

Total activations $\approx L\cdot M_{layer}$ (plus embedding and logits).

(Note: Llama-style SwiGLU and GQA change the constants, so use the formula for orders of magnitude, and measure for real planning.)

**Example:** $h=4096$, $s=4096$, $b=1$, no flash, no TP. $34\cdot4096\cdot4096\approx 570$ MB for the linear terms plus $5\cdot32\cdot4096^2\approx 2.7$ GB for scores ($a=32$). So about 3.3 GB per layer, or about 105 GB for 32 layers. With FlashAttention that falls to about 0.57 GB per layer, or about 18 GB.

## 3. The logits and loss bottleneck

The LM head produces $[b,s,V]$ logits. With $V=152$k, $b\,s=8192$, in fp32 that is $8192\times152000\times4\approx5$ GB, plus softmax and gradient copies of the same size, so about 15 GB at the end of the network. Fixes:
- **Vocab-parallel (TP) cross-entropy** (04).
- **Chunked / fused linear-cross-entropy** (Liger-Kernel, Apple's Cut-Cross-Entropy): compute the loss over token chunks and recompute logits in backward. It never materialises the full logits.

## 4. Activation (gradient) checkpointing

**Idea:** don't store all intermediate activations. Store only some, and **recompute** the rest during backward by re-running the forward of that segment.

- **Full checkpointing per layer:** store only each layer's *input* ($b\,s\,h$ per layer), and recompute the whole layer's forward in backward. Activation memory drops from $\sim34\,s\,b\,h$ per layer to $2\,s\,b\,h$ per layer plus one layer's worth live at a time.
- **Cost:** one extra forward, so total compute goes from $6ND$ to about $8ND$ (about 33% more FLOPs, usually about 20 to 30% slower in wall-clock).
- **Optimal segmenting** (Chen et al., "sublinear memory"): checkpoint every $\sqrt{L}$ layers, giving $O(\sqrt L)$ memory for one extra forward.

```python
from torch.utils.checkpoint import checkpoint
x = checkpoint(block, x, use_reentrant=False)      # non-reentrant is the recommended mode
```

## 5. Selective recomputation

Not all activations are equal. Some are **big but cheap to recompute** (attention scores, softmax, dropout, activation functions like SiLU), others are **small but expensive** (matmul outputs).

**Selective recompute (Megatron):** only recompute the attention core (QK, softmax, dropout, PV), which accounts for the $5as/h$ term, and keep everything else. That removes the quadratic memory for only about 2 to 3% extra compute (and with FlashAttention it is built in).

Policies available in modern stacks:
- **Per-op policies** (PyTorch's selective activation checkpointing): save matmul outputs, recompute pointwise ops, with a user policy function.
- **Per-layer ratio:** checkpoint only the first $k$ of $L$ layers (pipeline stage 0 holds the most in-flight activations, so checkpoint more there).
- **Memory-budget API** (`torch.compile` activation memory budget): the compiler picks what to save and recompute with a min-cut formulation.

## 6. Activation offloading

Move saved activations to **CPU memory** during forward, and prefetch them back before backward. It overlaps with compute over PCIe.
- Good when recompute is too expensive and the PCIe/NVLink-C2C bandwidth is available (Grace Hopper has a fast CPU link).
- Costs CPU memory and complexity. Often combined with recompute (offload some, recompute others).

## 7. Other activation-memory levers

| Lever | Effect |
|---|---|
| **Smaller micro-batch** $b$ | linear reduction, but lower GPU efficiency and (with PP) bigger bubbles |
| **Sequence parallelism** (04) | divides norm, dropout and residual activations by $t$ |
| **Context parallelism** (06) | divides *all* activations by $c$ |
| **PP** | each stage holds only $L/p$ layers, but 1F1B holds up to $p$ micro-batches in flight at stage 0 |
| **FlashAttention** | removes quadratic attention memory |
| **FP8 activations** | halve the saved activation bytes (Transformer Engine) |
| **Dropout removal** | modern LLM pretraining uses no dropout, so no masks to store |
| **Fused kernels** (norm, RoPE, SwiGLU) | avoid saving intermediates that fusion makes recomputable inside the kernel |
| **Lower-precision saved tensors** | compress activations stashed for backward (research and some frameworks) |

## 8. Memory budgeting recipe

For a given layout:
1. Model states per GPU (07 section 4).
2. Activations: (layers on this GPU) × (per-layer bytes after TP/SP/CP) × (in-flight micro-batches).
3. Logits and loss buffers.
4. Comm buffers (all-gather prefetch, DDP buckets, NCCL), CUDA context (about 0.5 to 1 GB) and allocator fragmentation (5 to 15%).
5. Compare to the GPU's capacity. If over budget, apply levers **in this order**: FlashAttention, sequence parallelism, selective recompute, chunked loss, ZeRO/FSDP sharding, full recompute, smaller $b$, TP/PP/CP, offload.

## 9. Measuring

```python
torch.cuda.reset_peak_memory_stats()
# run a few steps
print(torch.cuda.max_memory_allocated() / 2**30, "GiB peak allocated")
print(torch.cuda.max_memory_reserved()  / 2**30, "GiB reserved (includes fragmentation)")
torch.cuda.memory._record_memory_history()   # + _dump_snapshot() → visualise at pytorch.org/memory_viz
```

The **memory snapshot** viewer shows which allocations dominate at the peak, which is almost always right at the *start of backward* (all activations alive plus the first gradients) or in the **logits/loss** region.
