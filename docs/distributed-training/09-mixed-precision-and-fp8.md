# 09. Mixed precision, FP8 and low-precision training

Number-format background: [`../inference/06-quantization.md`](../inference/06-quantization.md) (section 1 table).

## 1. Why mixed precision

Lower precision gives **2 to 4× the tensor-core FLOPs** and **half the bytes** for weights, activations and communication. But some quantities are numerically delicate (small weight updates, reductions, softmax, norm statistics). **Mixed precision** keeps the delicate parts in fp32 and the heavy matmuls in 16-bit or 8-bit.

## 2. The standard recipe: BF16 compute, FP32 master weights

```
fp32 master weights  ──cast──▶ bf16 weights ──▶ forward/backward in bf16 ──▶ bf16 grads
        ▲                                                                       │
        └──── AdamW update in fp32 (fp32 m, v) ◀──── (cast/accumulate grads to fp32)
```

**Why keep fp32 masters?** An update is tiny relative to the weight: with learning rate $10^{-4}$ the change is about $10^{-4}$ of typical magnitude, but bf16 has only 7 explicit mantissa bits (relative spacing $2^{-7}\approx0.8\%$). Adding $10^{-4}\cdot w$ to a bf16 $w$ would be **rounded away** and the weight would never move. In fp32 (relative spacing $\approx 10^{-7}$) it survives.

## 3. FP16 vs BF16

| | FP16 | BF16 |
|---|---|---|
| Exponent / mantissa | 5 / 10 | 8 / 7 |
| Max value | 65,504 | about $3.4\times10^{38}$ |
| Underflow | small gradients flush to 0 | rare (fp32 range) |
| Needs loss scaling? | **yes** | no |
| Precision | better | worse |
| Today | legacy and some inference | **the default for training** |

### Loss scaling (needed for FP16)
Gradients can be smaller than FP16's minimum (about $6\times10^{-8}$ subnormal), so they underflow to zero. Multiply the loss by a scale $S$ (for example $2^{15}$) before backward, so gradients are scaled by $S$ too, then **unscale** before the optimizer step.

**Dynamic loss scaling:**
1. If any gradient is `inf` or `NaN`, **skip the step** and halve $S$.
2. If $N$ consecutive steps are finite (for example 2000), double $S$.

PyTorch: `torch.amp.GradScaler`. With BF16, none of this is needed.

## 4. What stays in higher precision

Even in "bf16 training", these are typically fp32:
- Master weights, Adam $m$ and $v$.
- **Normalisation statistics** (sum of squares), **softmax**, attention logits accumulation.
- **Loss** computation (log-softmax over a 150k vocab).
- **Gradient reductions**: reduce in fp32 when possible. Reducing in bf16 across thousands of ranks accumulates rounding error (a documented source of subtle quality loss or divergence at scale). Llama 3's report *(as I recall)* mentions fp32 gradient accumulation across micro-batches and reduce-scatter in fp32.
- **RoPE tables**, router logits and router softmax in MoE (sensitive).
- Matmul **accumulators** (tensor cores accumulate in fp32 internally).

## 5. FP8 training

Hopper (H100) and later have FP8 tensor cores at about 2× BF16 throughput.

**Formats:**
- **E4M3** (4 exponent, 3 mantissa bits, max about 448): more precision. Used for weights and activations in forward (and, in some recipes, everywhere).
- **E5M2** (max about 57,344): more range. Traditionally for gradients in backward.

**Scaling is mandatory** because the range is tiny. Each tensor (or block) $x$ is stored as $x_q=\text{round}(x/s)$ with a scale $s$ such that $\max|x|/s$ maps near the format max. The GEMM output is multiplied by $s_As_B$.

| Scaling scheme | How $s$ is chosen | Trade-off |
|---|---|---|
| **Delayed scaling** (Transformer Engine default) | from an amax history of previous iterations | no extra pass, but can lag behind sudden outliers |
| **Current (just-in-time) scaling** | amax of the current tensor | more robust, extra reduction pass |
| **Block / tile scaling** (DeepSeek-V3, MXFP8) | one scale per small block (for example 1×128 activations, 128×128 weights) | handles outliers well, more scale metadata |

**DeepSeek-V3 recipe** *(as I recall)*:
- FP8 for the three main GEMMs (forward, input-gradient, weight-gradient).
- **Fine-grained scaling:** 1×128 tiles for activations, 128×128 blocks for weights.
- **Promote partial sums to fp32** every 128 elements along $K$ (Hopper's FP8 accumulation in the tensor cores keeps limited bits, so periodic higher-precision accumulation avoids error build-up).
- Kept in BF16/FP32: embedding, LM head, MoE gating, normalisation, attention operators, and the master weights, gradients and optimizer states (with bf16 moments).
- Result: relative loss error versus BF16 below about 0.25% in their ablations.

**Transformer Engine** (NVIDIA) wraps Linear/LayerNorm/attention modules with FP8 autocast. **MXFP8** (Blackwell) uses block-32 scaling with E8M0 scales in hardware.

**Pitfalls:** loss spikes from outliers (SwiGLU can produce very large activations late in training), the need to keep selected layers in higher precision, and subtle interactions with checkpoint resume (scale history must be saved).

## 6. FP4 and below

- **NVFP4 / MXFP4 training** (Blackwell): E2M1 elements with block scales. Recent work (NVIDIA and others, 2025) reports pretraining at FP4 matching BF16 closely, using techniques like random Hadamard transforms, stochastic rounding for gradients, 2D block scaling for weights, and keeping a few sensitive layers in higher precision *(research is moving fast, so check current papers)*.
- **Stochastic rounding:** round up with probability proportional to the fractional part, so the *expected* value is exact, and it prevents systematic bias when accumulating tiny updates.
- **Quantization-aware training** is related but targets inference formats (see inference/06).

## 7. Low-precision optimizer state and communication

| Component | Option | Savings |
|---|---|---|
| Adam $m,v$ | bf16, fp8, or 8-bit block-wise (bitsandbytes), Adafactor-style factored $v$ | 4 to 8 B/param down to 2 B/param or less |
| Master weights | bf16 + stochastic rounding / Kahan compensation | 4 B/param |
| Gradient comm | bf16 or fp8 all-reduce/reduce-scatter (with error feedback or per-block scales) | 2 to 4× comm |
| Param all-gather (FSDP) | bf16 or fp8 | 2× |
| Activations saved for backward | fp8 | 2× |

Each step trades memory or speed for a risk to convergence, so validate against a bf16 baseline run with a **matched loss curve** over enough tokens.

## 8. Practical checklist

1. Start with **BF16 + fp32 master + fp32 reductions**. It is the safe baseline.
2. Add FP8 only after the pipeline is stable, and compare loss curves for at least a few billion tokens.
3. Always log **grad norm, loss, and the max |activation|** per layer (see 12). FP8 failures show up as slow divergence or sudden spikes.
4. Keep the sensitive modules listed above in higher precision.
5. Save **all scaling state** (amax histories, loss scale) in checkpoints.
6. Use the same numerics in evaluation as in training, or measure the gap.
