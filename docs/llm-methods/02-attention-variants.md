# 02. Attention variants

Attention is the expensive and memory-hungry part of inference, so most architecture innovation targets it. There are two pressures:

1. **Compute:** $O(T^2)$ over sequence length at prefill.
2. **Memory:** the **KV cache** grows linearly with $T$ and must be re-read every decode step.

Most of the variants below shrink one of these.

## 1. MHA, MQA, GQA

| Name | KV heads | KV cache per token per layer | Quality | Used by |
|---|---|---|---|---|
| **MHA** (multi-head) | $H$ | $2\,H\,d_h$ | baseline | GPT-2/3, Llama 1, early models |
| **MQA** (multi-query) | 1 | $2\,d_h$ | slightly worse | PaLM, Falcon, StarCoder |
| **GQA** (grouped-query) | $H_{kv}$, $1 < H_{kv} < H$ | $2\,H_{kv}\,d_h$ | about MHA | Llama 2 70B+, Llama 3, Qwen, Mistral, Gemma |

GQA shares each KV head across $G=H/H_{kv}$ query heads. It cuts the KV cache (and decode memory traffic) by $G\times$ with little quality loss. It is the default in nearly all current dense models. Qwen3-1.7B has $H=16$, $H_{kv}=8$, so $G=2$. Llama-3-8B has $32/8$, so $G=4$.

## 2. MLA: Multi-head Latent Attention (DeepSeek-V2/V3)

Instead of caching K and V per head, cache one **low-rank latent** per token and reconstruct K/V from it.

$$c_t^{KV} = W^{DKV} h_t \in \mathbb{R}^{d_c}, \qquad k_t = W^{UK} c_t^{KV},\quad v_t = W^{UV} c_t^{KV}$$

- Only $c^{KV}$ is cached, plus a small separate **decoupled RoPE key** (RoPE can't be folded into the compressed path directly).
- DeepSeek-V3 caches about $d_c + d_{rope} = 512 + 64 = 576$ numbers per token per layer, versus $2\cdot128\cdot128 = 32768$ for plain MHA with the same head count. That is roughly 57× smaller.
- At inference the up-projections can be **absorbed** into the Q and output matmuls ("weight absorption"), so you attend directly in latent space and never materialise full K/V.
- Quality is reported to match or beat MHA, which is why it's more than a pure compression trick.

Trade-off: more complex kernels (FlashMLA and similar), a different decode compute profile, and a less standard layout.

## 3. Local and sliding-window attention

Each token attends only to the last $w$ tokens.

- Compute and KV become $O(T\cdot w)$ and $O(w)$ for those layers.
- Information still propagates over $L$ layers, so the effective receptive field is about $L\cdot w$.
- **Mistral 7B** used a 4096 window with a rolling buffer cache.
- **Gemma 2/3** and others **interleave** local and global layers (for example about 5 local to 1 global in Gemma 3), so only the global layers pay for full-length KV.
- gpt-oss alternates banded (local) and full attention layers.

## 4. Attention sinks

Models learn to dump probability mass on the first token(s), because softmax must sum to 1 even when nothing is relevant.

- **StreamingLLM:** keep the first few "sink" tokens plus a recent window, which gives stable infinite-length streaming without re-prefill. Dropping the first token otherwise causes a quality collapse.
- **Learned sink logits** (gpt-oss): an explicit per-head extra logit in the softmax denominator, which lets heads "attend to nothing".

## 5. Sparse attention

Attend to a *selected subset* of keys.

- Fixed patterns (Longformer, BigBird): local plus global plus random.
- **Learned or dynamic selection:** DeepSeek's native sparse attention (NSA) and DeepSeek Sparse Attention (in V3.2-Exp, as I recall) use a cheap "indexer" to pick the top-$k$ keys per query, making long-context decode close to $O(T)$ or better in practice.
- Quest, MInference and similar methods are inference-time sparsity.

## 6. Linear attention and its descendants

Replace softmax with a kernel feature map so attention becomes a **recurrence** with a fixed-size state:

$$S_t = S_{t-1} + \phi(k_t)\,v_t^\top,\qquad o_t = S_t^\top \phi(q_t)$$

- Constant memory per token (no growing KV cache), $O(T)$ compute.
- Plain linear attention loses recall quality. Newer ones add **gating and delta rules** (Gated DeltaNet, RetNet, GLA). Hybrids that mix a few full-attention layers with many linear layers (for example Qwen3-Next, MiniMax, Kimi Linear, as I recall) try to get most of both.
- See `06-alternative-architectures.md` for the full picture.

## 7. FlashAttention (the algorithm, not a model change)

Exact attention, but computed in tiles with an *online softmax* so the $S\times T$ score matrix never touches HBM. It changes speed and memory, not the math. Covered in `../inference/05-attention-kernels.md`.

## 8. QK-norm

RMSNorm on Q and K (per head) before the dot product. It bounds the logit magnitude, so training is more stable at high learning rates and large scale, and it avoids attention-logit blow-up. Used in Qwen3, Gemma 3, OLMo 2 and others. No inference-time memory cost, only a small elementwise op.

## 9. Other tweaks you'll see

- **Attention logit soft-capping** (Gemma 2): $\text{cap}\cdot\tanh(\text{logit}/\text{cap})$.
- **No bias** in projections: most modern models drop biases (Qwen2 kept QKV bias, Qwen3 dropped it).
- **Cross-layer KV sharing:** later layers reuse earlier layers' KV (YOCO and Character.AI style), which cuts the cache further.
- **Multi-token / differential attention** and similar: research variants, rarely in production.

## 10. Summary: how to read an attention config

Given `num_attention_heads`, `num_key_value_heads`, `head_dim`:

- `kv_heads == heads` is MHA, `kv_heads == 1` is MQA, anything between is GQA.
- KV bytes per token $= 2 \cdot L \cdot H_{kv}\cdot d_h \cdot \text{bytes}$.
- Look for `sliding_window`, `layer_types`, `use_sliding_window`, `kv_lora_rank` (MLA), `qk_nope_head_dim` / `qk_rope_head_dim` (MLA) in the config to spot the exotic variants.
