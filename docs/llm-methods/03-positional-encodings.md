# 03. Positional encodings and long context

Self-attention is **permutation-invariant**: without extra information, "dog bites man" and "man bites dog" look the same. Position information must be injected.

## 1. Families

| Method | How | Used by |
|---|---|---|
| Sinusoidal (absolute) | add fixed sin/cos vectors to embeddings | original Transformer |
| Learned absolute | learned vector per position, added | GPT-2, BERT |
| Relative bias (T5) | learned scalar bias on logits per distance bucket | T5 |
| **ALiBi** | subtract a linear penalty $m_h\cdot(i-j)$ from logits | BLOOM, MPT |
| **RoPE** | rotate Q/K by a position-dependent angle | Llama, Qwen, Mistral, DeepSeek, Gemma, almost everyone |
| NoPE | no positional encoding (causal mask leaks order) | some layers in Llama 4 ("iRoPE") |

## 2. RoPE in detail

Pair up dimensions of each head vector. Rotate pair $i$ at position $p$ by angle $p\,\omega_i$:

$$\omega_i = \theta^{-2i/d_h}, \quad i=0,\dots,\tfrac{d_h}{2}-1$$

$$\begin{pmatrix} x'_{2i}\\ x'_{2i+1}\end{pmatrix}=\begin{pmatrix}\cos p\omega_i & -\sin p\omega_i\\ \sin p\omega_i & \cos p\omega_i\end{pmatrix}\begin{pmatrix} x_{2i}\\ x_{2i+1}\end{pmatrix}$$

Key property: $\langle R_m q, R_n k\rangle = \langle q, R_{n-m}k\rangle$, so scores depend only on **relative distance**, yet it is applied as an absolute transformation to Q and K. That means it is cheap, fits in the KV cache (cache the already-rotated K), and needs no extra parameters.

- **Low $i$ (high frequency):** rotates fast and encodes local, fine-grained position.
- **High $i$ (low frequency):** rotates slowly and encodes long-range position.
- **Layouts:** "interleaved" pairs $(x_{2i}, x_{2i+1})$ versus "rotate-half" pairs $(x_i, x_{i+d_h/2})$. They are mathematically equivalent up to a permutation of dimensions, but a checkpoint must be run with the layout it was trained with. `qwen3_ref.py` uses rotate-half (the HF convention). Mixing them up is a classic silent bug.
- **Only Q and K** are rotated. V and the output are not.
- **$\theta$ (base):** 10,000 originally. Llama 3 uses 500,000, Qwen3 uses 1,000,000. A larger base means slower rotation and better long-range resolution.

## 3. Why long context is hard

A model trained at length $T_{train}$ has never seen angles beyond $T_{train}\omega_i$ for the low-frequency dimensions. At longer lengths those dimensions take "unseen" values and quality collapses. Plus attention gets diluted over many tokens, and cost grows.

## 4. Context-extension techniques

All of them rescale RoPE so that longer positions map into the range seen in training, usually followed by a short fine-tune.

- **Position Interpolation (PI):** divide all positions by a factor $s = T_{new}/T_{train}$. It is simple, but it squeezes the high-frequency dims too, which hurts local resolution.
- **NTK-aware scaling:** instead scale the **base** $\theta \to \theta\cdot s^{d_h/(d_h-2)}$, which stretches low frequencies a lot and high frequencies little.
- **YaRN:** interpolate *per frequency band*. High-frequency dims are left alone, low-frequency dims are interpolated, and a middle band is blended. It also applies an attention temperature correction ($\approx 0.1\ln s + 1$ on logits). It is the most common extension method (Qwen, DeepSeek, and others).
- **LongRoPE, Llama 3 scaling:** search or hand-tuned per-dimension factors. Llama 3.1 uses a frequency-dependent smoothing scheme to reach 128k.
- **Dual Chunk Attention and similar:** remap positions at inference time to stay within the trained range.

Practical notes:
- Many checkpoints ship a `rope_scaling` entry in `config.json`. The Qwen3 family says to enable YaRN (factor about 4) to go from 32k to about 128k, with a small quality cost on short texts, because most runtimes apply static scaling.
- **Inference engines must implement the same scaling as training** or outputs degrade silently.

## 5. Beyond RoPE tricks

- **iRoPE (Llama 4):** interleave layers with RoPE and layers with *no* positional encoding (global attention) plus temperature scaling of attention at long lengths, to generalise to very long context.
- **Hybrid local and global layers** (Gemma 3): local layers use a small RoPE base, global layers use a large base.
- **MLA** needs the *decoupled RoPE* trick (see 02).
- **M-RoPE** (Qwen-VL): multi-axis RoPE for text, image-height and image-width (and time for video).

## 6. The "effective context" gap

A model that *accepts* 128k tokens may not *use* them well. Benchmarks like needle-in-a-haystack, RULER and LongBench test this. Typical failure modes are "lost in the middle" (weaker recall for mid-prompt content), degraded reasoning over many distractors, and cost blow-up in KV memory. Long-context training data, YaRN-style extension, and architectures with cheaper long-range state (see 02 and 06) are the response.
