# 05. Attention kernels

## 1. The naive implementation and its problem

`qwen3_ref.py` computes:

```python
scores = einsum(q, k) / sqrt(d)      # [H, S, T]   materialised in memory
probs  = softmax(scores)             # [H, S, T]   read + written again
out    = einsum(probs, v)
```

Three kernels, and the $[H,S,T]$ matrix is written to and read from HBM several times. For $S=T=8192$, $H=16$ that is 1 G elements (about 4 GB in fp32) per layer. It is $O(T^2)$ **memory** and **memory traffic**, and attention ends up memory-bound even during prefill.

## 2. Online softmax (the key trick)

Standard softmax needs the max and the sum over the whole row before it can normalise. The **online** version streams over key blocks, keeping running statistics:

For a row, process key block $j$ with scores $s^{(j)}$:

$$
\begin{aligned}
m^{(j)} &= \max\big(m^{(j-1)},\ \max s^{(j)}\big)\\
\ell^{(j)} &= e^{m^{(j-1)}-m^{(j)}}\,\ell^{(j-1)}+\textstyle\sum e^{\,s^{(j)}-m^{(j)}}\\
O^{(j)} &= e^{m^{(j-1)}-m^{(j)}}\,O^{(j-1)}+e^{\,s^{(j)}-m^{(j)}}\,V^{(j)}
\end{aligned}
$$

At the end: $O=O^{(last)}/\ell^{(last)}$ and $\text{logsumexp}=m+\ln\ell$.

Intuition: whenever a larger max shows up, **rescale** everything accumulated so far by $e^{m_{old}-m_{new}}$. The result is exactly equal to the full softmax-attention (not an approximation).

## 3. FlashAttention (v1)

Tile $Q$, $K$, $V$ so that each tile fits in **SRAM / shared memory**.

```
for each Q-block (kept in SRAM):
    init m=-inf, l=0, O=0     (on-chip)
    for each K,V-block:
        load K_j, V_j  (HBM → SRAM)
        S = Q_i K_j^T / sqrt(d)    (on-chip, tensor cores)
        apply causal mask
        online-softmax update of m, l, O
    write O_i (and logsumexp) once to HBM
```

- HBM traffic drops from $O(T^2)$ to $O(T^2 d / M)$ with $M$ = SRAM size, and **memory** from $O(T^2)$ to $O(T)$.
- Exact. Backward recomputes the scores instead of storing them.
- **Causal skipping:** blocks entirely above the diagonal are skipped, saving about 2× FLOPs.

## 4. FlashAttention-2 and -3

- **FA2:** fewer non-matmul FLOPs (rescale lazily), better parallelism (also across the sequence dimension, so one head and one batch can use many SMs), better warp partitioning (split Q across warps, not K, to avoid shared-memory reductions). About 2× faster than FA1, reaching 50 to 70% of A100 peak.
- **FA3 (Hopper):** uses **WGMMA** (async warpgroup MMA) and **TMA** (async bulk copies), overlaps softmax with matmul ("ping-pong" between warpgroups), and supports FP8 with block-wise quantization and incoherent processing. It reaches about 600 to 750 TFLOP/s on H100.
- Blackwell-era versions (FA4 and similar) target the newer tensor-memory architecture *(details approximate)*.
- **FlashInfer, cuDNN attention, xFormers, PyTorch SDPA** are alternative or wrapper implementations. SDPA dispatches to flash, memory-efficient or math backends.

## 5. Decode attention is a different problem

At decode $S=1$: one query row against $T$ keys per head. There's very little work along the query dimension, so FA's usual parallelisation (over Q-blocks and heads and batch) **under-fills the GPU** when batch and heads are small and $T$ is large.

**Flash-Decoding / split-KV:** also parallelise over the **KV sequence dimension**.

```
split T into P chunks → each thread block computes a partial (m_p, l_p, O_p) for its chunk
reduce: m = max m_p;   l = Σ e^{m_p - m} l_p;   O = Σ e^{m_p - m} O_p / l
```

The same online-softmax algebra makes the merge exact. The kernel is bandwidth-bound: its goal is to **saturate HBM bandwidth** while reading KV once.

**GQA decode optimisation:** query heads sharing a KV head are processed *together* so each KV tile is loaded once and reused for $G$ query rows (a tiny GEMM of $G\times d_h$ against $d_h\times T$). This lifts AI from 1 to $G$, and it is what makes MLA (huge effective $G$) tensor-core friendly.

## 6. Paged and varlen variants

- **Paged attention kernel:** gathers K/V blocks via the block table (see 04).
- **Varlen / ragged:** packed tokens with `cu_seqlens_q/k`. One launch handles prefill chunks and decodes mixed together.
- **Prefix and chunked prefill:** queries are the new chunk, keys are *cache plus new*, so $S\ne T$ with the mask offset $T-S$.
- **Two-kernel approach:** some engines use one kernel for prefill and one for decode, others a unified kernel.

## 7. MLA kernels

After weight absorption MLA decode becomes **MQA with a single 576-wide KV latent and 128 query heads**, so AI is huge (about 128) and tensor-core-bound rather than memory-bound. FlashMLA, FlashInfer and cuDNN ship specialised kernels (with FP8 KV and paged layout).

## 8. Sparse and sliding-window attention

- Sliding window: restrict the K loop to the window, a trivial change.
- Block-sparse and top-$k$: an indexer chooses which KV blocks to visit. The kernel then gathers those blocks (NSA / DSA style).
- Attention sinks add a constant to the softmax denominator, a tiny change to the epilogue: $\ell \mathrel{+}= e^{\text{sink}-m}$.

## 9. Numerics

- Scores and softmax stats in **fp32**. P cast to fp16/bf16 for the PV matmul.
- Masked entries use $-\infty$. Handle fully-masked rows (all $-\infty$) to avoid NaN (when $m=-\infty$, then $e^{-\infty-(-\infty)}$ is NaN).
- Use the exp2 trick: $e^x=2^{x\log_2 e}$, folding $\log_2 e$ into the scale, because hardware has fast `exp2`.
- FP8 attention needs per-block scales and care with P's range (P in [0,1] fits e4m3 poorly without scaling).

## 10. Kernel-writing checklist (for this repo)

1. Choose the tile sizes $(B_q, B_k)$ so Q, K, V tiles plus accumulators fit shared memory and registers.
2. Use tensor-core MMA for $QK^\top$ and $PV$ (fp16 inputs, fp32 accumulate).
3. Keep $m,\ell$ in registers per row.
4. Mask only on diagonal blocks. Skip blocks above it.
5. Coalesced loads, plus async copies and double-buffering to hide latency.
6. For decode: split-KV plus reduction kernel, and GQA head packing.
7. Validate against the reference (`qwen3_ref.py`'s `_attention`) on random inputs with both $S=T$ and $S<T$.
