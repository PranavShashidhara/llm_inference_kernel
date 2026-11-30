# Qwen3 reference forward pass: code and math

Walkthrough of `python/tinyinfer/models/qwen3_ref.py` with the equation behind each step.
Line numbers refer to that file.

## Notation

| Symbol | Meaning | Config field |
|---|---|---|
| $S$ | number of new tokens in this call (prompt length at prefill, 1 at decode) | |
| $T$ | total keys seen so far (cached + new); $T \ge S$ | |
| $L$ | number of layers | `num_hidden_layers` |
| $d$ | hidden size | `hidden_size` |
| $H$ | query heads | `num_attention_heads` |
| $H_{kv}$ | key/value heads | `num_key_value_heads` |
| $d_h$ | head dim | `head_dim` |
| $d_{ff}$ | MLP intermediate size | `intermediate_size` |
| $V$ | vocab size | `vocab_size` |
| $\varepsilon$ | norm epsilon | `rms_norm_eps` |
| $\theta$ | RoPE base | `rope_theta` |
| $G = H / H_{kv}$ | GQA group size | |

Weights are stored as `[out, in]` and applied as `x @ W.T`, so every linear layer is $y = xW^\top$.
Note that $H d_h$ need not equal $d$ in Qwen3 (`head_dim` is set explicitly).

---

## 1. Embedding (`:153`)

$$X^{(0)} = E[\text{ids}] \in \mathbb{R}^{S \times d}$$

$E \in \mathbb{R}^{V \times d}$ is `model.embed_tokens.weight`. This is a row lookup, with no matmul.

## 2. Layer loop (`:155-160`)

For layer $\ell = 0, \dots, L-1$, with pre-norm residual blocks:

$$
\begin{aligned}
H_a &= \text{RMSNorm}(X^{(\ell)};\, g^{\ell}_{\text{in}}) \\
X' &= X^{(\ell)} + \text{Attn}_\ell(H_a) \\
H_m &= \text{RMSNorm}(X';\, g^{\ell}_{\text{post}}) \\
X^{(\ell+1)} &= X' + \text{MLP}_\ell(H_m)
\end{aligned}
$$

$g_{\text{in}}$ is `input_layernorm.weight` and $g_{\text{post}}$ is `post_attention_layernorm.weight`.

## 3. RMSNorm (`:63-67`)

For a vector $x \in \mathbb{R}^n$ and learned gain $g \in \mathbb{R}^n$:

$$\text{RMSNorm}(x; g)_i = \frac{x_i}{\sqrt{\frac{1}{n}\sum_{j=1}^{n} x_j^2 + \varepsilon}} \cdot g_i$$

- It is applied independently to each row (token).
- There is no mean subtraction and no bias, unlike LayerNorm.
- The math runs in fp32, then the result is cast back to the input dtype.

## 4. Attention (`:95-129`)

### 4.1 Projections (`:99-101`)

$$
Q = H_a W_q^\top \in \mathbb{R}^{S \times H d_h},\quad
K = H_a W_k^\top \in \mathbb{R}^{S \times H_{kv} d_h},\quad
V = H_a W_v^\top \in \mathbb{R}^{S \times H_{kv} d_h}
$$

These are reshaped to $Q \in \mathbb{R}^{S\times H\times d_h}$ and $K, V \in \mathbb{R}^{S\times H_{kv}\times d_h}$.

### 4.2 QK-norm (`:104-105`)

An RMSNorm over the $d_h$ axis, applied separately to every head at every position, with shared gains $g_q, g_k \in \mathbb{R}^{d_h}$:

$$q_{s,h} \leftarrow \text{RMSNorm}(q_{s,h};\, g_q), \qquad k_{s,h} \leftarrow \text{RMSNorm}(k_{s,h};\, g_k)$$

This happens before RoPE. V is not normalized.

### 4.3 RoPE (`:70-81`)

Frequencies, for $i = 0, \dots, d_h/2 - 1$:

$$\omega_i = \theta^{-2i/d_h}$$

For a token at absolute position $p$, the angle is $\phi_{p,i} = p\,\omega_i$.

The code uses the **rotate-half** layout. Split each head vector into halves $x = [x^{(1)};\, x^{(2)}]$ with $x^{(1)}, x^{(2)} \in \mathbb{R}^{d_h/2}$, then:

$$
\begin{aligned}
x'^{(1)}_i &= x^{(1)}_i \cos\phi_{p,i} - x^{(2)}_i \sin\phi_{p,i} \\
x'^{(2)}_i &= x^{(2)}_i \cos\phi_{p,i} + x^{(1)}_i \sin\phi_{p,i}
\end{aligned}
$$

This is a 2D rotation of the pair $(x_i,\, x_{i+d_h/2})$ by $\phi_{p,i}$. It is applied to Q and K only.

It makes the dot product depend only on relative position:

$$\langle R_m q,\; R_n k \rangle = \langle q,\; R_{n-m}\, k \rangle$$

### 4.4 KV cache (`:110-114`)

$$K_{\text{all}} = [K_{\text{cache}};\, K_{\text{new}}],\qquad V_{\text{all}} = [V_{\text{cache}};\, V_{\text{new}}] \qquad (T \text{ rows})$$

The cached keys are already RoPE-rotated at their original positions, so they are never recomputed.

### 4.5 GQA expansion (`:117-119`)

Query head $h$ attends using KV head $\lfloor h / G \rfloor$:

$$K_{s,h} \leftarrow K_{s,\lfloor h/G \rfloor},\qquad V_{s,h} \leftarrow V_{s,\lfloor h/G \rfloor}$$

`repeat_interleave` along the head axis produces exactly this mapping, so consecutive query heads share a KV head.

### 4.6 Scores, mask, softmax (`:122-127`)

For each head $h$, query index $s \in [0, S)$, key index $t \in [0, T)$:

$$\text{score}_{h,s,t} = \frac{q_{s,h} \cdot k_{t,h}}{\sqrt{d_h}}$$

Query $s$ has absolute position $T - S + s$. The causal mask is:

$$
M_{s,t} =
\begin{cases}
0 & t \le T - S + s \\
-\infty & \text{otherwise}
\end{cases}
$$

$$
P_{h,s,:} = \text{softmax}\big(\text{score}_{h,s,:} + M_{s,:}\big),
\qquad
\text{softmax}(z)_t = \frac{e^{z_t - \max z}}{\sum_{u} e^{z_u - \max z}}
$$

Scores and softmax run in fp32. $P$ is cast to fp16 before the next step.

Special cases:
- Prefill: $S = T$, so the mask is the usual lower triangle.
- Decode: $S = 1$, so the single query sees all $T$ keys.

### 4.7 Weighted sum and output projection (`:128-129`)

$$o_{s,h} = \sum_{t=0}^{T-1} P_{h,s,t}\; v_{t,h}$$

The heads are concatenated, $O = [o_{\cdot,1};\, \dots;\, o_{\cdot,H}] \in \mathbb{R}^{S \times H d_h}$, then:

$$\text{Attn}(H_a) = O\, W_o^\top \in \mathbb{R}^{S \times d}$$

Putting 4.1 to 4.7 together, per head:

$$
\text{head}_h = \text{softmax}\!\left(\frac{\text{RoPE}(\text{norm}(Q_h))\;\text{RoPE}(\text{norm}(K_{\lfloor h/G\rfloor}))^\top}{\sqrt{d_h}} + M\right) V_{\lfloor h/G\rfloor}
$$

## 5. MLP: SwiGLU (`:131-135`)

$$
\text{MLP}(H_m) = \Big( \text{SiLU}(H_m W_{\text{gate}}^\top) \;\odot\; (H_m W_{\text{up}}^\top) \Big)\, W_{\text{down}}^\top
$$

$$\text{SiLU}(z) = z\,\sigma(z) = \frac{z}{1 + e^{-z}}$$

Shapes: $W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{d_{ff} \times d}$, $W_{\text{down}} \in \mathbb{R}^{d \times d_{ff}}$, and $\odot$ is elementwise.

## 6. Final norm and logits (`:165-166`)

$$
\begin{aligned}
\hat{X} &= \text{RMSNorm}(X^{(L)};\, g_{\text{final}}) \\
\text{logits} &= \hat{X}\, W_{\text{lm}}^\top \in \mathbb{R}^{S \times V}
\end{aligned}
$$

If `tie_word_embeddings` is true, $W_{\text{lm}} = E$. The code also falls back to $E$ when `lm_head.weight` is absent (`:88`).

## 7. Greedy decoding (`:169-181`)

Prefill runs one forward pass on the whole prompt and fills the cache. Then, for each new token:

$$y_{n} = \arg\max_{v}\; \text{logits}_{-1,v}, \qquad \text{feed } y_n \text{ back with } S = 1,\ \text{position} = |\text{cache}|$$

Only the **last row** of the logits is used. The other rows are computed but discarded, which is wasteful at prefill and fine for a reference.

---

## Cost summary (per layer, per forward call)

| Step | FLOPs (multiply-adds) | Notes |
|---|---|---|
| Q proj | $S\,d\,(H d_h)$ | |
| K, V proj | $2\,S\,d\,(H_{kv} d_h)$ | smaller because of GQA |
| $QK^\top$ | $H\,S\,T\,d_h$ | quadratic in length at prefill |
| $PV$ | $H\,S\,T\,d_h$ | |
| O proj | $S\,(H d_h)\,d$ | |
| MLP | $3\,S\,d\,d_{ff}$ | gate, up and down |

At decode ($S=1$) every matmul becomes a matrix-vector product over the full weight matrix. This is why decode is memory-bandwidth bound, and it is the reason fused and quantized kernels matter.

## Where this differs from vanilla Llama-style attention

1. **QK-norm** (4.2): per-head RMSNorm on Q and K before RoPE.
2. **Explicit `head_dim`**: $H d_h$ can differ from $d$, so $W_q$ is not square and $W_o$ maps back from $H d_h$ to $d$.
3. **No biases** on the projections in this reference.

## Debugging notes

- Compare against HF per layer using `return_hidden=True`. HF's last hidden state already includes the final norm, but `hidden["layers"][L-1]` here is the raw pre-norm output.
- `hidden["absmax"]` tracks $\max|X^{(\ell)}|$ per layer. fp16 overflows at 65504, so this flags residual-stream blow-up.
