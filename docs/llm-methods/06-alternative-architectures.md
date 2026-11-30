# 06. Alternatives and hybrids to softmax attention

Motivation: softmax attention has $O(T^2)$ prefill and a KV cache that grows with $T$. Can we get a **fixed-size state** and **$O(T)$** compute while keeping quality?

## 1. The recurrent view

Any of these can be written as a recurrence with a hidden state $S_t$ of fixed size:

$$S_t = f(S_{t-1}, x_t),\qquad y_t = g(S_t, x_t)$$

- Training can often be **parallelised across time** (via scan or chunked algorithms), so it is as efficient as a Transformer.
- Inference is **constant memory and constant time per token**, with no KV cache.
- The catch: a fixed state is a lossy summary, so **exact recall** of arbitrary earlier tokens ("what was the 3rd word of the prompt?") is harder than with attention, which keeps everything.

## 2. Linear attention

Replace $\exp(q\cdot k)$ with $\phi(q)\cdot\phi(k)$:

$$o_t=\frac{\phi(q_t)^\top S_t}{\phi(q_t)^\top z_t},\quad S_t=S_{t-1}+\phi(k_t)v_t^\top,\quad z_t = z_{t-1}+\phi(k_t)$$

Fast, but the state only ever **adds**, so old information can't be overwritten and quality lags. Newer designs fix this:

| Method | Key idea |
|---|---|
| **RetNet** | adds an exponential decay $\gamma$ on the state |
| **GLA** (gated linear attention) | data-dependent gate on the decay |
| **DeltaNet** | "delta rule": *correct* the memory at key $k_t$ toward $v_t$ instead of just adding (online regression) |
| **Gated DeltaNet** | delta rule plus a forget gate. Strong recall for its size. Used in recent hybrids. |
| **RWKV (v4 to v7)** | RNN-style time-mix and channel-mix, with data-dependent decay in later versions |

## 3. State-space models (SSMs)

Classic linear dynamical system, discretised:

$$h_t = \bar A h_{t-1} + \bar B x_t,\qquad y_t = C h_t$$

- **S4 / S5:** fixed (time-invariant) $A,B,C$, so it can be computed as a long convolution.
- **Mamba (S6):** makes $B, C$ and the step size $\Delta$ **input-dependent** ("selective"), so the model can choose what to remember or ignore. It loses the convolution trick, so it uses a **hardware-aware parallel scan** kernel.
- **Mamba-2 / SSD:** shows SSMs and (a form of) linear attention are two views of one structured-matrix family, which allows matmul-heavy, tensor-core-friendly implementations.

## 4. Hybrids (where the field has landed)

Pure recurrent models are weaker at precise retrieval and in-context learning. Pure attention is expensive. Hybrids interleave:

- **Jamba (AI21):** Mamba layers with occasional attention layers (about 1 in 8) plus MoE.
- **Zamba, Samba, Hymba, Nemotron-H, Falcon-H1:** various mixes of SSM and attention blocks.
- **MiniMax-01 / M1:** "lightning attention" (a linear variant) with periodic softmax layers.
- **Qwen3-Next (as I recall):** mostly Gated DeltaNet layers with periodic gated full-attention layers, plus a high-sparsity MoE.
- **Kimi Linear (as I recall):** a gated delta-style linear attention with periodic full-attention layers.
- Local-global attention (Gemma 3, see 02) is a hybrid *within* attention.

Typical ratio is **few attention layers (1 in 4 to 1 in 8)** carrying the exact-recall duty and the rest linear or SSM layers handling cheap sequence mixing. The KV cache then exists only for the attention layers, so a long-context cache shrinks 4 to 8×, and the recurrent layers keep a small fixed state per sequence.

## 5. Inference implications

| | Transformer | Recurrent / hybrid |
|---|---|---|
| Per-token decode cost | grows with $T$ (read all KV) | constant (read the state) |
| Memory per sequence | $O(T)$ | $O(1)$ for recurrent layers, $O(T)$ only for attention layers |
| Prefix caching | easy (cache KV blocks) | harder: state is a *single* snapshot, so you must checkpoint states at chosen positions |
| Batching and paging | PagedAttention | per-request state slots, plus a hybrid cache manager (vLLM handles hybrid models with extra machinery) |
| Speculative decoding | rollback = truncate KV | rollback needs state checkpoints or recomputation |
| Kernels | FlashAttention | chunked scan / SSD kernels (Triton, `flash-linear-attention`, `mamba-ssm`) |

## 6. Diffusion language models (dLLMs)

Instead of left-to-right, start from a fully **masked** (or noised) sequence and iteratively **unmask many tokens in parallel** over several denoising steps.

- Examples: LLaDA, Dream, Mercury (Inception), Gemini Diffusion (announced).
- Pros: parallel token generation (potentially a big speedup), bidirectional context, and natural infilling.
- Cons: quality at matched size has generally lagged strong autoregressive models. KV caching is non-trivial because attention is bidirectional. The number of denoising steps eats much of the speedup. Ecosystem and kernels are immature.
- Status: promising and active, but not mainstream for general chat at the time of my knowledge.

## 7. Other directions

- **Byte-level models** (Byte Latent Transformer, MambaByte): drop the tokenizer and use dynamic patching.
- **Looped / recurrent-depth Transformers:** reuse layers for variable compute per token.
- **Test-time compute** methods (see 07) trade tokens for accuracy rather than changing the architecture.
- **Multi-token prediction (MTP)** heads: predict several future tokens at once. Used in training for a better signal and at inference for speculation (see `../inference/07-speculative-decoding.md`).

## 8. Decision cheat-sheet

- Need maximum quality and ecosystem support: **dense or MoE Transformer with GQA**.
- Need long context cheaply: **local-global attention, MLA, or hybrid linear**.
- Need tiny constant-memory streaming on-device: **RWKV or Mamba-type**.
- Experimenting with parallel decoding: **diffusion LMs**.
