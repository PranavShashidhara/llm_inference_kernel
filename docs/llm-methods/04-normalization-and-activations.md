# 04. Normalization and activations

## 1. Why normalise

Deep residual networks have activations whose scale drifts with depth. Normalisation keeps each layer's input in a sane range so gradients are stable and the learning rate can be larger.

## 2. LayerNorm vs RMSNorm

**LayerNorm** (GPT-2, BERT):

$$\text{LN}(x)_i = \frac{x_i - \mu}{\sqrt{\sigma^2+\varepsilon}}\,g_i + b_i,\quad \mu=\tfrac1n\sum x_j,\ \sigma^2=\tfrac1n\sum (x_j-\mu)^2$$

**RMSNorm** (Llama, Qwen, DeepSeek, Gemma; current default):

$$\text{RMS}(x)_i = \frac{x_i}{\sqrt{\tfrac1n\sum_j x_j^2+\varepsilon}}\,g_i$$

- Drops mean-centering and the bias, with the same quality in practice.
- Fewer ops and only one reduction (sum of squares), so it is cheaper, and it is easy to fuse.
- Compute in **fp32** then cast back. fp16 sum-of-squares can overflow.
- Variants: Gemma uses $(1+g)$ as the gain. Some models add a **post-norm** *and* pre-norm (Gemma 2/3 "sandwich": norm before and after each sublayer), OLMo 2 puts the norm after the sublayer output.

## 3. Pre-norm vs post-norm

| | Formula | Notes |
|---|---|---|
| Post-norm (original) | $x \leftarrow \text{Norm}(x + f(x))$ | good final quality at small depth, but needs warmup and is unstable when deep |
| **Pre-norm** | $x \leftarrow x + f(\text{Norm}(x))$ | stable at depth, so it is the standard. The residual path is an unobstructed "identity highway". |

Pre-norm side effect: the residual stream's magnitude grows with depth. That is why there's a **final norm** before the LM head, and why fp16 inference needs the per-layer `absmax` check that `qwen3_ref.py` provides. Some outlier channels reach thousands.

## 4. QK-norm and other norms in the block

- **QK-norm:** RMSNorm over $d_h$ for Q and K (see 02).
- **Norm placement**, from simplest to heaviest: pre-norm only (Llama, Qwen), plus QK-norm (Qwen3, Gemma 3), plus post-sublayer norms (Gemma 2/3).
- **Hyper-connections / mHC** (research from ByteDance and DeepSeek, as I recall): learned mixing of multiple residual streams. Not mainstream yet.

## 5. Activation functions in the FFN

The FFN is $x \to \text{up-project} \to \text{nonlinearity} \to \text{down-project}$.

| Name | Formula | Used by |
|---|---|---|
| ReLU | $\max(0,x)$ | original Transformer |
| GELU | $x\,\Phi(x)$ | GPT-2/3, BERT |
| SiLU / Swish | $x\,\sigma(x)$ | building block below |
| **GLU family** | $\text{act}(xW_g)\odot(xW_u)$ | gated; better quality per parameter |
| **SwiGLU** | $\text{SiLU}(xW_g)\odot xW_u$ | Llama, Qwen, DeepSeek, Mistral (the default) |
| GeGLU | $\text{GELU}(xW_g)\odot xW_u$ | Gemma, T5 v1.1 |

$$\text{SwiGLU}(x)=\big(\text{SiLU}(xW_g)\odot xW_u\big)W_d$$

- Three matrices instead of two. To keep parameter count comparable, $d_{ff}$ is set to about $\tfrac{8}{3}d$ (rounded) instead of $4d$. Many models use larger ratios.
- The gating lets the network modulate which features pass, giving a measurable quality gain at the same compute.
- Inference note: gate and up projections share the same input, so engines often **fuse them into one GEMM** ($W_{gu}=[W_g;W_u]$ is one matrix) and fuse SiLU-mul into the epilogue.

## 6. Activation sparsity (niche)

ReLU-family models have many exact zeros, which allows skipping work (PowerInfer, "Deja Vu"). SwiGLU models have soft sparsity, so ReLU-fication or thresholding is needed. This is a research direction for edge inference.

## 7. Numerical formats note

- **BF16** has an 8-bit exponent (same range as fp32) and 7-bit mantissa. It is robust to overflow, and training standard.
- **FP16** has a 5-bit exponent (max 65504) and 10-bit mantissa. It is more precise but can overflow in big-activation models. The repo's reference uses fp16, hence the range check.
- Norm statistics and softmax should always accumulate in fp32.
