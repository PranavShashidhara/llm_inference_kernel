# 01. Transformer foundations

The baseline everything else modifies: the **decoder-only Transformer** (GPT-style).

## 1. The task: next-token prediction

An autoregressive LM models

$$P(x_1,\dots,x_n) = \prod_{t=1}^{n} P(x_t \mid x_{<t})$$

It is trained to minimise cross-entropy on the next token:

$$\mathcal{L} = -\frac{1}{n}\sum_{t} \log P_\theta(x_t \mid x_{<t})$$

**Causal masking** means position $t$ may only look at positions $\le t$. That is what lets one forward pass train on all $n$ positions at once, and what lets inference reuse past work (the KV cache, see `../inference/02-kv-cache.md`).

## 2. Tokenization

Models read **token ids**, not characters.

- **BPE (byte-pair encoding):** start from bytes or characters and repeatedly merge the most frequent adjacent pair until the vocab reaches the target size. Used by GPT, Llama 3, Qwen, DeepSeek.
- **Byte-level BPE:** the base alphabet is the 256 bytes, so any string is representable and there is no "unknown token".
- **SentencePiece / Unigram:** Llama 1/2, Gemma. Works on raw text and treats whitespace as a symbol.
- **Vocab sizes:** about 32k (Llama 2), 128k (Llama 3), about 152k (Qwen3), about 129k (DeepSeek-V3), 256k (Gemma). Bigger vocab means fewer tokens per text (cheaper attention and KV) but a bigger embedding and LM head.
- **Special tokens:** BOS/EOS, chat-template markers (`<|im_start|>`, and so on), and tool-call and thinking markers in newer models.
- Tokenization is why LLMs are bad at character counting and digit arithmetic. Some models split numbers digit by digit on purpose.

## 3. Embedding

$$X^{(0)} = E[\text{ids}], \quad E \in \mathbb{R}^{V\times d}$$

**Weight tying:** the LM head reuses $E$ (logits $= \hat{X} E^\top$). It saves $V\!\cdot\! d$ parameters. It matters for small models, where the embedding is a big share of the total (Qwen3-0.6B/1.7B/4B tie, larger ones don't).

## 4. The decoder block (modern "Llama-style" recipe)

```
x ← x + Attn( RMSNorm(x) )
x ← x + FFN ( RMSNorm(x) )          # FFN = SwiGLU, or MoE
```

- **Residual stream:** the $S\times d$ tensor that every block reads from and adds to. This is the central object. Interpretability work treats each sublayer as writing a small update into it.
- **Pre-norm:** the norm sits *before* each sublayer, which makes deep nets train stably (see 04).
- **Attention** moves information *between* positions. **FFN** processes each position *independently* and holds much of the "knowledge" (roughly two-thirds of block parameters).

### Scaled dot-product attention

$$\text{Attn}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_h}} + M\right)V$$

The $\sqrt{d_h}$ keeps the logits' variance near 1, so the softmax doesn't saturate. $M$ is the causal mask. Multi-head means doing this $H$ times in parallel on different learned projections and concatenating.

### FFN (SwiGLU)

$$\text{FFN}(x) = \big(\text{SiLU}(xW_g)\odot xW_u\big)W_d$$

## 5. Counting parameters

For a dense GQA model, per layer:

| Part | Params |
|---|---|
| $W_q$ | $d \cdot H d_h$ |
| $W_k, W_v$ | $2\cdot d \cdot H_{kv} d_h$ |
| $W_o$ | $H d_h \cdot d$ |
| FFN (gate, up, down) | $3\cdot d \cdot d_{ff}$ |
| Norms | $\approx 2d$ (plus $2d_h$ for QK-norm) |

Total $\approx L\cdot(\text{above}) + V d$ (tied) or $+\,2Vd$ (untied).

**Worked example, Qwen3-1.7B** (from its config: $L=28$, $d=2048$, $H=16$, $H_{kv}=8$, $d_h=128$, $d_{ff}=6144$, $V=151936$, tied):

- attention per layer: $2048\cdot2048 + 2\cdot2048\cdot1024 + 2048\cdot2048 \approx 12.6$M
- FFN per layer: $3\cdot 2048\cdot 6144 \approx 37.7$M
- per layer about 50.3M, times 28 is about 1.41B ("non-embedding" params)
- embedding $151936\cdot2048 \approx 311$M
- total about 1.72B, which matches the name

Always check numbers like these against the real `config.json` (and the safetensors shapes), not just memory.

## 6. Context length

The maximum number of positions the model was trained or extended to handle. Cost grows because attention is $O(T^2)$ in compute at prefill and the KV cache is $O(T)$ in memory. Positional encoding is the main thing that limits extrapolation beyond the trained length (see 03).

## 7. Encoder vs decoder vs encoder-decoder

| Type | Examples | Attention | Use |
|---|---|---|---|
| Encoder-only | BERT | bidirectional | classification, embeddings |
| Encoder-decoder | T5, original Transformer | enc bidirectional, dec causal and cross | translation, seq2seq |
| **Decoder-only** | GPT, Llama, Qwen, DeepSeek | causal | generation. This is what essentially all modern chat LLMs use. |

Decoder-only won because it scales cleanly, trains on raw text with one objective, and one architecture handles every task through prompting.

## 8. Emergent behaviours to know about

- **In-context learning:** the model adapts to examples in the prompt without weight updates.
- **Chain of thought:** generating intermediate reasoning tokens improves accuracy, because each token is a fixed amount of computation, so more tokens means more compute. This is the basis for "reasoning models" (see 07).
- **Hallucination:** the model optimises plausible next tokens, not truth. Retrieval, tool use and RL against verifiable rewards reduce but don't eliminate it.
