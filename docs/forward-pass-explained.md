# The Qwen3 forward pass, term by term

This explains every step you implement in `models/qwen3_ref.py` (architecture.md §14.6). Read it top to bottom once: the terms are in the order the data flows through the model.

Notation: `seq` = number of tokens, `H` = `hidden_size`, `n_heads` = `num_attention_heads`, `n_kv` = `num_key_value_heads`, `D` = `head_dim`. Check the real values in the checkpoint's `config.json`. Do not hardcode numbers from this file.

---

## 0. The big picture

```
token ids  ->  embedding  ->  [ layer 1 ] -> [ layer 2 ] -> ... -> [ layer N ]  ->  final norm  ->  lm_head  ->  logits
                               (attention + MLP, repeated N times)
```

- **Token ids** are integers from the tokenizer, shape `[seq]`.
- **Embedding** looks up a row of a big table for each id. The result `x` has shape `[seq, H]`. This is one vector of length `H` per token.
- **Layer** is one transformer block. Every layer has the same structure and its own weights.
- **Logits** are the final scores, shape `[seq, vocab_size]`: one score per vocabulary word for each position. The logits at the last position are used to pick the next token.

---

## 1. Residual stream

`x` (shape `[seq, H]`) is the running state that flows through all layers. Each sub-block (attention, MLP) reads `x` and **adds** its result back to it:

```python
x = x + attention(norm(x))
x = x + mlp(norm(x))
```

That `x = x + ...` is the **residual add** (or skip connection). Why it matters:
- Each layer only has to learn a small correction instead of rebuilding the whole vector.
- Gradients (and, for you, errors) flow cleanly through the `+`.
- The values in `x` can grow large over many layers. That is why the doc asks you to log `x.abs().max()` per layer (see section 12).

---

## 2. RMSNorm

Normalizes each token's vector so its values have a stable scale.

```
rmsnorm(x, w) = x * rsqrt(mean(x^2) + eps) * w
```

- `mean(x^2)` is taken over the last dimension (the `H` values of **one** token), so each token is handled independently.
- `rsqrt` is `1 / sqrt(...)`.
- `eps` (from config, `rms_norm_eps`) avoids dividing by zero.
- `w` is a learned weight of shape `[H]`, one scale per channel.
- **Compute in fp32, then cast back to fp16.** Squaring fp16 values can overflow or lose precision. The doc says to do the math in fp32 for this reason.

```python
def rmsnorm(x, w, eps):
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * w.float()).to(x.dtype)
```

Where it is used: `input_layernorm` (before attention), `post_attention_layernorm` (before the MLP), the final norm, and the QK-norms.

It is called RMS-norm because it uses the root-mean-square and does **not** subtract the mean (unlike LayerNorm).

---

## 3. Q, K, V projections (no biases)

Attention needs three versions of each token:
- **Q (query):** "what am I looking for?"
- **K (key):** "what do I contain?"
- **V (value):** "what do I hand over if someone attends to me?"

Each is a matrix multiply of the normalized input `h` with a weight matrix:

```
q = h @ Wq.T      # [seq, H] @ [H, n_heads*D]  -> [seq, n_heads*D]
k = h @ Wk.T      # [seq, H] @ [H, n_kv*D]     -> [seq, n_kv*D]
v = h @ Wv.T      # [seq, H] @ [H, n_kv*D]     -> [seq, n_kv*D]
```

- **`.T`**: PyTorch stores `nn.Linear` weights as `[out_features, in_features]`, so you transpose to multiply. (`torch.nn.functional.linear(h, W)` does `h @ W.T` for you.)
- **No biases** means you do not add anything after the multiply. Many other models do. Qwen3 does not.

**Reshape to `[seq, heads, head_dim]`:** the projection output is one long vector per token. You split it into heads:

```python
q = q.view(seq, n_heads, D)
k = k.view(seq, n_kv,   D)
v = v.view(seq, n_kv,   D)
```

A **head** is an independent attention "channel" of size `D`. Different heads can learn to look for different things (nearby words, the subject of a sentence, and so on).

---

## 4. QK-norm

New in Qwen3. Before applying RoPE, normalize each Q head and each K head with an RMSNorm over `head_dim`:

```python
q = rmsnorm(q, q_norm_weight, eps)   # applied over the last dim (D), per head
k = rmsnorm(k, k_norm_weight, eps)
```

- `q_norm.weight` and `k_norm.weight` each have shape `[D]` and are shared across heads.
- The order matters: **QK-norm first, then RoPE.**
- Purpose: it keeps the attention scores from growing too large, which stabilizes training. For you it is just one extra step. (Llama has no QK-norm, which is why the doc says the fallback model is "the same minus QK-norm".)

---

## 5. RoPE (rotary position embedding)

Attention by itself does not know word order. RoPE injects position by **rotating** the Q and K vectors by an angle that depends on the token's position. After rotation, the dot product `q . k` depends on the *relative* distance between the two tokens.

How it works:
1. Split the `D` values of a head into pairs and treat each pair as a point in a 2D plane.
2. Rotate pair `i` by angle `position * freq_i`.
3. The frequencies are `freq_i = theta^(-2i / D)` for `i = 0 .. D/2 - 1`, where `theta = rope_theta` from config. Low `i` rotates fast, high `i` rotates slowly.

**Rotate-half layout** is the specific way the pairs are arranged. The pair partners are `x[i]` and `x[i + D/2]`, so you split the head into two halves:

```
x1 = x[..., :D/2]
x2 = x[..., D/2:]
out = concat( x1*cos - x2*sin ,  x2*cos + x1*sin )
```

where `cos` and `sin` are `cos(position * freq)` and `sin(position * freq)`, shape `[seq, D/2]`, broadcast over heads.

```python
def apply_rope(x, cos, sin):          # x: [seq, heads, D]; cos, sin: [seq, 1, D/2]
    x1, x2 = x[..., : D // 2], x[..., D // 2 :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
```

Gotchas:
- Apply RoPE to **Q and K only**, never V.
- The wrong pairing (interleaved `x[2i], x[2i+1]` instead of halves) gives garbage. Use halves for this model.
- `positions` are `0, 1, 2, ...` for a plain prompt.

---

## 6. GQA (grouped-query attention)

Standard attention has one K and one V per Q head. **GQA** uses fewer K/V heads than Q heads so the KV cache is smaller.

- `n_heads` query heads, `n_kv` key/value heads, with `n_kv < n_heads`.
- Each KV head serves `group = n_heads / n_kv` query heads.
- Query heads `0..group-1` use KV head 0, the next `group` use KV head 1, and so on.

In your reference, the simplest approach is to repeat each KV head `group` times so shapes match:

```python
k = k.repeat_interleave(group, dim=1)   # [seq, n_kv, D] -> [seq, n_heads, D]
v = v.repeat_interleave(group, dim=1)
```

Use `repeat_interleave` (each head copied in place, in a row), not `repeat` (which tiles the whole block). That mismatch is a classic bug.

Why it matters later: the KV cache stores `n_kv` heads, not `n_heads`, so memory per token is `group` times smaller. Your decode kernel will need to handle this mapping.

---

## 7. Causal softmax attention

For each head, each token decides how much to look at every earlier token.

```
scores  = (Q @ K.T) / sqrt(D)         # [seq, seq] per head
scores  = scores + causal_mask        # forbid looking at future tokens
weights = softmax(scores, dim=-1)     # each row sums to 1
out     = weights @ V                 # [seq, D]
```

- **Scale `1/sqrt(D)`:** without it, dot products of length-`D` vectors grow with `D` and push softmax into saturation.
- **Causal mask:** token `t` may only attend to tokens `0..t`. Implement it by setting `scores[t, j] = -inf` for `j > t` before the softmax. `torch.triu(..., diagonal=1)` builds the mask.
- **Softmax in fp32:** exponentials of fp16 scores can overflow or lose precision. Cast scores to fp32 for the softmax, then cast the weights back to fp16 before `@ V`.
- **Softmax** turns a row of scores into probabilities: `exp(s_j) / sum_k exp(s_k)`.

```python
scores = (q.transpose(0,1) @ k.transpose(0,1).transpose(-1,-2)) / math.sqrt(D)   # [heads, seq, seq]
scores = scores.float().masked_fill(mask, float("-inf"))
w = torch.softmax(scores, dim=-1).to(v.dtype)
out = w @ v.transpose(0,1)                                                      # [heads, seq, D]
out = out.transpose(0,1).reshape(seq, n_heads * D)                              # merge heads
```

---

## 8. o_proj and the residual add

After attention, the heads are concatenated back to `[seq, n_heads*D]` and multiplied by the output projection:

```python
attn_out = out @ Wo.T            # [seq, n_heads*D] -> [seq, H]
x = x + attn_out                 # residual add
```

`o_proj` mixes information across heads and maps back to the model width `H`.

---

## 9. The MLP (SwiGLU)

The second half of each layer. It processes each token independently (no mixing between tokens).

```python
h = rmsnorm(x, post_attention_layernorm.weight)
mlp_out = down( silu(gate(h)) * up(h) )
x = x + mlp_out                  # residual add
```

- `gate`, `up`: `[H] -> [I]`, where `I = intermediate_size` (bigger than `H`).
- `down`: `[I] -> [H]`.
- All three are plain matrix multiplies with no bias: `h @ Wgate.T`, `h @ Wup.T`, `act @ Wdown.T`.
- **SiLU** (also called swish): `silu(z) = z * sigmoid(z)`. `torch.nn.functional.silu`.
- `silu(gate(h)) * up(h)` is an element-wise product. The `gate` branch decides how much of the `up` branch passes through. This gated structure is called **SwiGLU**.

Most of the model's parameters and most of the compute live in these matmuls (and in the projections of section 3).

---

## 10. The final norm and lm_head

After the last layer:

```python
x = rmsnorm(x, final_norm.weight)
logits = x @ lm_head.T           # [seq, H] @ [H, vocab] -> [seq, vocab]
```

- **`lm_head`** ("language-model head") projects each hidden vector to one score per vocabulary token.
- **Tied embeddings** (`tie_word_embeddings = true` in config): `lm_head` is **the same matrix** as the input embedding table, so there is no separate `lm_head.weight` in the checkpoint. Use `embed_tokens.weight` for both. If it is false, load `lm_head.weight` separately.
- For generation you only need the last position's logits: `logits[-1]`, then `argmax` for greedy decoding.

---

## 11. Loading weights from `.safetensors`

- **safetensors** is a simple, safe tensor file format. A model is split into shards (`model-00001-of-0000N.safetensors` and so on) plus an index JSON.
- Read them with `safetensors.torch.load_file(path)` (returns `dict[name -> Tensor]`) or `safe_open` for lazy per-tensor loading.
- Names follow a pattern, for example `model.layers.{i}.self_attn.q_proj.weight`, `...k_proj`, `...v_proj`, `...o_proj`, `...q_norm.weight`, `...k_norm.weight`, `...mlp.gate_proj`, `...up_proj`, `...down_proj`, `...input_layernorm.weight`, `...post_attention_layernorm.weight`, plus `model.embed_tokens.weight` and `model.norm.weight`. Print the keys once to confirm; do not trust this list from memory.
- Move them to the GPU and cast to fp16.
- **`config.json`** holds the sizes (`hidden_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `intermediate_size`, `rms_norm_eps`, `rope_theta`, `vocab_size`, `tie_word_embeddings`). Read it with `json.load`; never hardcode.

---

## 12. fp16 range check

fp16 can represent magnitudes only up to **65504**. Anything bigger becomes `inf`, which turns into NaN downstream. Qwen3 was trained in bf16 (a wider range), so some activations might overflow in fp16.

The check: after every layer, log `x.abs().max().item()` and watch for values approaching 65504, or `inf`/NaN in the logits. Record what you see in `LEARNING_LOG.md`. If overflow happens, the doc's fallback is to keep the residual stream in fp32 and, failing that, switch models.

---

## 13. The golden file and layer-by-layer parity

- **Hidden states:** the `x` after each layer. HF returns them as a tuple when you pass `output_hidden_states=True` (the first entry is the embedding output, the last is after the final norm).
- **`golden.pt`** is what `tests/golden.py` saves from HF: input ids, hidden states per layer, final logits, and 32 greedy tokens, for 3 or 4 fixed prompts.
- **Parity test:** run your forward on the same input ids, compare your per-layer `x` to the golden one, and print max and mean absolute error per layer. The first layer where the error jumps tells you which op (norm, QK-norm, RoPE, GQA, mask, MLP) is wrong.
- **Greedy decoding** (`argmax` at each step, no sampling) must reproduce the golden 32 tokens exactly. That is the final pass condition.

Small fp16 differences are expected (about 1e-3 to 1e-2 absolute in hidden states). Large jumps are bugs.

---

## Quick reference: shapes for one layer

| Step | Input | Output |
|---|---|---|
| `input_layernorm` | `[seq, H]` | `[seq, H]` |
| `q_proj` / `k_proj` / `v_proj` | `[seq, H]` | `[seq, n_heads*D]` / `[seq, n_kv*D]` / `[seq, n_kv*D]` |
| reshape | | `[seq, heads, D]` |
| QK-norm, RoPE | `[seq, heads, D]` | same |
| GQA repeat | K, V `[seq, n_kv, D]` | `[seq, n_heads, D]` |
| attention | Q, K, V | `[seq, n_heads*D]` after merging heads |
| `o_proj` + residual | | `[seq, H]` |
| `post_attention_layernorm` | `[seq, H]` | `[seq, H]` |
| `gate` / `up` | `[seq, H]` | `[seq, I]` |
| `down` + residual | `[seq, I]` | `[seq, H]` |
