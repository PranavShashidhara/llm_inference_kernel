# 04. PagedAttention and prefix caching

## 1. The problem

Output length is unknown at admission, so naive servers reserve `max_len` of contiguous KV per request. That causes:
- **Internal fragmentation:** reserved but never used.
- **External fragmentation:** free memory in unusable gaps.
- **No sharing:** identical prefixes are stored repeatedly.

The vLLM paper measured only about 20 to 40% of KV memory holding real data in prior systems.

## 2. PagedAttention (vLLM)

Borrow **virtual memory paging** from operating systems.

- Split the KV cache into fixed-size **blocks** (for example 16 tokens each; a block holds K and V for those tokens across kv-heads, per layer).
- A sequence has a **block table**: logical block $j$ maps to physical block id. Blocks need not be contiguous in memory.
- Allocate a new block only when the previous one fills up. Waste is at most one partial block per sequence.

```
sequence A logical:  [b0][b1][b2]        block table A: 0→7, 1→2, 2→9
sequence B logical:  [b0][b1]            block table B: 0→7(shared!), 1→4
physical pool:       0 1 [2] 3 [4] 5 6 [7] 8 [9] ...
```

### The attention kernel changes

Instead of `K[seq, t]` with contiguous `t`, the kernel does:

```
for each logical block j of the sequence:
    phys = block_table[seq, j]
    load K[phys, :, head, :], V[phys, ...]
    accumulate online-softmax attention over those block_size tokens
```

The extra indirection costs little because blocks are a coalesced chunk. Block size is a tuning knob (small gives less waste, large gives more efficient loads and less table overhead).

## 3. Copy-on-write sharing

- **Parallel sampling / beam search:** the $n$ candidates share the prompt's blocks (reference counted). When one writes into a shared partially-filled block, it **copies on write** first.
- **Same prefix across requests:** physical blocks reused (below).

## 4. Prefix caching (automatic)

Idea: KV for a token depends only on the tokens **before** it. If two prompts share the first $m$ tokens, their KV for those $m$ tokens is identical, so reuse it and skip that prefill compute.

vLLM-style implementation: hash each *full block*, chained with the previous block's hash:

$$h_j=\text{hash}(h_{j-1},\ \text{tokens in block } j,\ \text{extra keys like LoRA id})$$

Lookup finds the longest chain of cached blocks. Blocks have a refcount. When unused they go into an **LRU free list** but stay valid until evicted.

Properties:
- Only **full** blocks are cached (partial last block is recomputed).
- The match must be an exact prefix, because a changed token invalidates everything after it.
- Different adapters, multimodal inputs and cache salts must be part of the hash for correctness (and for tenant isolation, since cache hits are observable through timing).

Use cases that benefit hugely: system prompts, RAG with fixed documents, multi-turn chat (the history is the prefix), agent loops, few-shot prompts, shared tool definitions.

## 5. RadixAttention (SGLang)

Store KV in a **radix tree (compressed trie) keyed by token sequences**.

- Edges are token spans, nodes point to KV blocks.
- A new request walks the tree to find the longest matching prefix, reuses it, and inserts the new tail.
- **LRU eviction of leaves**, with in-use nodes protected by reference counts.
- A cache-aware scheduler orders requests to maximise hits (it behaves roughly like a DFS over the tree).

Compared with hashed blocks: finer granularity (token-level matches rather than whole-block), explicit structure, and more natural for tree-shaped workloads (branching reasoning, few-shot). The two ideas are converging in practice.

## 6. Extending the cache hierarchy

- **Tiered storage:** GPU HBM, then CPU DRAM, then local SSD, then remote. Systems: LMCache, Mooncake store, vLLM KV connectors.
- **Cross-instance sharing:** a global KV pool lets any replica reuse a prefix computed elsewhere (this also enables disaggregated prefill).
- **Non-prefix reuse (CacheBlend and similar):** reuse KV for chunks that are *not* at the prompt start (RAG documents) by partially recomputing to fix cross-attention. This is lossy and experimental.

## 7. Costs and gotchas

- Block tables must be uploaded to the GPU each step (small, but contributes to CPU overhead).
- Fragmentation is now only **block-granular**, so very small blocks mean big tables.
- Hit rates depend on workload. Random prompts give zero benefit and small overhead.
- Hybrid and SSM models complicate prefix caching (see 02 section 7).
- **Security:** timing side channels reveal whether someone else's prompt shared your prefix, so per-tenant salts are needed in multi-tenant setups.
- Sliding-window layers can free blocks that fall out of the window (a hybrid manager must handle per-layer-type lifetimes).

## 8. Minimal data structures to know (for writing your own)

```
BlockAllocator: free_list, ref_count[block], hash→block map, LRU of evictable
SequenceState:  token_ids, block_table (list[int]), num_cached_tokens
Step:           flat token tensor, positions, slot_mapping (where to write new KV),
                block_tables [num_seqs, max_blocks], seq_lens, cu_seqlens
KV write:       kv_cache[layer][slot_mapping[i]] = (k_i, v_i)      # "reshape_and_cache" kernel
```

The `slot_mapping` is `block_id * block_size + offset_in_block` for each new token. Writing new K/V into the paged pool is its own small kernel.
