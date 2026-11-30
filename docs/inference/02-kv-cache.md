# 02. The KV cache

## 1. What and why

At each layer, attention for the new token needs the **keys and values of all previous tokens**. These depend only on earlier tokens (causal), so they never change. Cache them instead of recomputing.

Without cache: generating token $n$ re-runs the whole $n$-token prefix, so $O(n^2)$ forward work in total (cubic-ish with attention). With cache: each step only processes the new token. Projections are $O(1)$ per step and attention is $O(T)$.

In `qwen3_ref.py`:

```python
cache[i] = (k, v)            # per layer, [T, kv_heads, head_dim]
k = torch.cat([cache[i][0], k], dim=0)   # grow by the new token(s)
```

Note that cached K is stored **after RoPE** (rotated at its own absolute position), so it is never recomputed.

## 2. Size formula

$$\text{KV bytes per token}=2\times L\times H_{kv}\times d_h\times b$$

($2$ = K and V, $b$ = bytes per element.) For a sequence of length $T$ and $B$ concurrent sequences, multiply by $T\cdot B$.

| Model | per token (fp16) | 4k context | 32k context | 128k context |
|---|---|---|---|---|
| Qwen3-1.7B | 112 KiB | 0.44 GiB | 3.5 GiB | 14 GiB |
| Llama-3.1-8B | 128 KiB | 0.5 GiB | 4 GiB | 16 GiB |
| Llama-3.1-70B | 320 KiB | 1.25 GiB | 10 GiB | 40 GiB |

Compare: Llama-3.1-8B *weights* are about 16 GB in fp16. At about 128k context, **one** sequence's KV equals the whole model. With many users, KV dominates memory.

**Capacity planning:** `max concurrent tokens = (GPU mem × util − weights − activations/workspace) / KV-bytes-per-token`.

## 3. How the cache is laid out

- **Contiguous per-sequence buffer** (simple, as in the reference). It needs the maximum length reserved up front, causing **internal fragmentation** (reserved but unused) and **external fragmentation**. Early servers wasted 60 to 80% of KV memory this way.
- **Paged / block layout** (vLLM): fixed-size blocks (for example 16 tokens) allocated on demand, with a per-sequence **block table** mapping logical to physical blocks. Waste drops below about 4%. See 04.
- **Layout details that matter for kernels:** `[blocks, block_size, kv_heads, head_dim]` vs head-major; the K layout is often chosen so the QK dot product reads contiguous $d_h$ vectors, and V so PV reads coalesced.

## 4. Shrinking the cache

| Technique | What it does | Cost / trade-off |
|---|---|---|
| **GQA / MQA** | fewer KV heads (architecture) | must be trained in |
| **MLA** | cache a low-rank latent (about 576 values per layer-token in DeepSeek-V3) | different kernels, trained in |
| **KV quantization** | store K/V in FP8 or INT8 or INT4 | small accuracy loss. Keys are more sensitive than values. Per-head or per-token scales. |
| **Sliding window / local layers** | keep only the last $w$ tokens in those layers | architecture change, or approximated at inference |
| **Eviction / sparsification** | drop unimportant tokens: H2O (heavy hitters), StreamingLLM (sinks and recents), SnapKV, Scissorhands | lossy, can hurt retrieval |
| **Token merging / compression** | summarise old KV | research-grade |
| **Cross-layer sharing** | layers reuse each other's KV | architecture change |
| **Offloading** | move cold KV to CPU or NVMe and prefetch (LMCache, FlexGen, Mooncake store) | PCIe/NVLink latency |

## 5. Prefix sharing

Many requests share a prefix (system prompt, few-shot examples, a long document, chat history). Their KV for that prefix is identical, so compute it once and **share** it. Details in 04 (prefix caching, RadixAttention). This turns repeated-prefix prefill from $O(S)$ into nearly free.

## 6. Cache correctness pitfalls

- **Position bookkeeping:** new tokens need absolute positions = current cache length, as in `forward` (`start = cache[0][0].shape[0]`). Wrong positions silently corrupt RoPE.
- **Mask offset:** with $S$ new queries and $T$ total keys, the causal mask is `kpos > T - S + s` (see the math doc).
- **Batching with ragged lengths:** padding vs packed variable-length (varlen) kernels with `cu_seqlens`.
- **Rollback:** speculative decoding rejects some drafted tokens, so the cache must be truncated to the accepted length.
- **Beam search / parallel sampling:** multiple continuations share a prefix. Use copy-on-write blocks.
- **dtype mismatch:** cache in fp16 but queries in fp32 means silent casts and wasted bandwidth.

## 7. Cache for non-attention layers

SSM / linear-attention layers carry a **fixed-size recurrent state** instead of a growing KV (see `llm-methods/06`). Hybrid models need a cache manager handling both kinds, and prefix caching needs state *snapshots*.

## 8. Cost model for decode attention

Per step per sequence: read $T\cdot 2L H_{kv}d_h b$ bytes. At $T=32\text{k}$ for Qwen3-1.7B fp16 that is 3.5 GiB, which is comparable to reading the weights (about 3.4 GB). So at long context, **attention KV traffic rivals weight traffic even at batch 1**. Hence the emphasis on KV compression for long-context serving.
