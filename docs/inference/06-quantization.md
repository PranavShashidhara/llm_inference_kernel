# 06. Quantization

Store (and ideally compute with) numbers in fewer bits. Because decode is memory-bound (see 01), **fewer bytes means proportionally faster decode and more room for KV**.

## 1. Number formats

| Format | Bits | Layout (sign/exp/mant) | Range / notes |
|---|---|---|---|
| FP32 | 32 | 1/8/23 | reference, accumulators |
| TF32 | 19 (stored in 32) | 1/8/10 | tensor-core math on Ampere+ |
| FP16 | 16 | 1/5/10 | max 65504, can overflow |
| **BF16** | 16 | 1/8/7 | fp32 range, low precision. Training and inference default. |
| **FP8 E4M3** | 8 | 1/4/3 | max about 448, for weights and activations |
| **FP8 E5M2** | 8 | 1/5/2 | max about 57344, for gradients |
| INT8 | 8 | integer $[-128,127]$ | needs scale |
| INT4 / NF4 | 4 | integer or normal-float levels | needs group scales |
| **MXFP4** | 4 | E2M1 elements, block of 32 share an E8M0 scale | OCP microscaling standard, used by gpt-oss |
| **NVFP4** | 4 | E2M1 elements, block of 16 share an FP8 (E4M3) scale plus a per-tensor scale | Blackwell native |
| Ternary / 1.58-bit | about 1.6 | $\{-1,0,1\}$ | BitNet, needs training from scratch |

## 2. Affine quantization

$$q=\text{clamp}\Big(\text{round}\big(\tfrac{x}{s}\big)+z,\ q_{min},\ q_{max}\Big),\qquad \hat x=s\,(q-z)$$

- **Symmetric:** $z=0$, $s=\max|x|/q_{max}$. Simple, so used for weights.
- **Asymmetric:** $z\ne0$, for ranges not centred on 0 (activations after ReLU-like ops).
- **Granularity** of the scale $s$ (finer means more accurate but more metadata):
  - per-tensor, then per-channel (per output row of $W$), then **per-group** (for example 64 or 128 weights along $k$), then per-block (16 or 32 as in MX formats).
- Quantization error per element is bounded by $s/2$. Outliers inflate $s$ for everyone in the group, which is the central difficulty.

## 3. What gets quantized

| Target | Name | Effect |
|---|---|---|
| Weights only | **W4A16, W8A16** | cuts memory and decode bandwidth. Compute still in fp16, with **dequantize on the fly** inside the GEMM. |
| Weights and activations | **W8A8** (INT8 or FP8), W4A8, W4A4 | also uses low-precision tensor cores, so a **compute** speedup for prefill and big batches |
| KV cache | **KV-FP8 / INT8 / INT4** | more concurrent tokens and less decode attention traffic |
| Everything (training) | FP8 / FP4 training | DeepSeek-V3 FP8 pretraining |

**Rule of thumb:** weight-only 4-bit gives the best latency at small batch (memory-bound). W8A8 (especially FP8) is best for high-throughput serving (compute-bound). Mixing is common (for example W4A8).

## 4. Post-training quantization (PTQ) methods

### Round-to-nearest (RTN)
Just round. Fine at 8-bit, loses quality at 4-bit, especially for small models.

### GPTQ
Layer-wise: quantize columns of $W$ one at a time and **update the remaining columns to compensate** the error, using second-order information (the Hessian of the layer's output error, $H=2XX^\top$, from a small calibration set). It descends from Optimal Brain Surgeon. It is data-dependent and slow-ish (minutes to hours) but accurate at 3 to 4 bits.

### AWQ (Activation-aware Weight Quantization)
Observation: about 1% of weight channels (those multiplied by large activations) matter disproportionately. Instead of keeping them in fp16, **scale them up before quantization** ($W\cdot\text{diag}(s)$, fold $1/s$ into the activation) so their relative error shrinks. It is simple, fast, hardware-friendly (uniform 4-bit), and it generalises well.

### SmoothQuant
Activations have outlier channels (hard to quantize), while weights are easy. Migrate the difficulty:

$$Y=(X\,\text{diag}(s)^{-1})\,(\text{diag}(s)\,W),\quad s_j=\frac{\max|X_j|^\alpha}{\max|W_j|^{1-\alpha}}$$

Makes both ranges moderate, enabling W8A8.

### Others
- **LLM.int8():** mixed-precision decomposition with outlier columns kept in fp16.
- **QuIP / QuIP# / AQLM / QTIP / SpinQuant / QuaRot:** rotate (Hadamard) weights and activations to spread out outliers, or use vector quantization and codebooks, for 2 to 3 bit quality.
- **HQQ:** calibration-free, fast.
- **SqueezeLLM:** non-uniform quantization plus sparse outliers.

## 5. GGUF and llama.cpp quant types

- **GGUF:** a single-file format with metadata, tokenizer and tensors, used by llama.cpp and Ollama.
- **Legacy:** `Q4_0`, `Q4_1`, `Q5_0`, `Q8_0` (block of 32 weights with one scale).
- **K-quants:** `Q2_K` to `Q6_K`, with super-blocks of 256 containing sub-blocks with their own quantized scales. Suffix `_S/_M/_L` means small, medium or large mixes (important tensors such as attention-V and the output get more bits).
- **I-quants:** `IQ1_S` to `IQ4_XS`, with codebook and importance-matrix-driven quantization for very low bits.
- Effective bits per weight are higher than the nominal number because of scales (for example Q4_K_M is about 4.8 bpw).

## 6. Quantization-aware training (QAT)

Simulate quantization during (continued) training, with straight-through gradient estimators, so the model adapts. Google released QAT versions of Gemma 3. QAT recovers most of the 4-bit quality gap that PTQ leaves. Models trained natively in low precision (gpt-oss's MXFP4 MoE weights) skip the gap entirely.

## 7. KV-cache quantization

- Per-token or per-head scales stored beside the data. FP8 (E4M3) KV is common and nearly lossless. INT4 KV (KIVI, KVQuant) needs care: **keys have outlier channels, so quantize per-channel; values per-token**.
- The kernel dequantizes tiles in-register inside attention. Scales add a little bandwidth.
- Doubling KV capacity roughly doubles max concurrency and halves decode-attention traffic.

## 8. How a quantized GEMM kernel actually works

W4A16 example (Marlin, Machete, ExLlama, AWQ kernels):

```
for each k-tile:
    load packed int4 weights (8 per 32-bit word) + group scales   ← 4× fewer bytes
    unpack to fp16 in registers (shift, mask, subtract zero-point, multiply scale)
    feed tensor core MMA with fp16 activations
```

- Weights are **pre-shuffled offline** into a layout that makes unpacking cheap and matches the MMA fragment order.
- At small batch it is memory-bound, so unpack cost is hidden and you get up to about 4× speedup versus fp16. At large batch the dequant ALU work can hurt, so use W8A8 or FP8 there.
- FP8 GEMM (H100+): the tensor cores consume FP8 directly with fp32 accumulate. Use per-tensor or per-block scales, with scale application in the epilogue. Accumulation precision issues are handled by promotion every few MMA steps (DeepSeek-V3 style).

## 9. Accuracy expectations (rough, workload-dependent)

| Scheme | Typical quality vs bf16 |
|---|---|
| FP8 weights and activations, FP8 KV | about lossless |
| INT8 W8A8 (SmoothQuant) | about lossless |
| 4-bit GPTQ / AWQ (g128) | small drop (about 0.5 to 2% on benchmarks). Larger drop on small models and reasoning or long-CoT tasks. |
| 3-bit | noticeable loss unless QAT or vector quantization |
| 2-bit | usable only with advanced methods, big loss on reasoning |

**Always evaluate on your task.** Perplexity under-reports damage to long reasoning and tool use.

## 10. Practical checklist

1. Start with FP8 (if H100 or newer), else INT8 or W4A16 AWQ.
2. Quantize KV to FP8 if you are KV-bound.
3. Keep embeddings, the LM head, norms and often the first and last layers in higher precision.
4. Use a calibration set that matches deployment data.
5. Check numerics: scale layout, group size, zero-point conventions differ across libraries.
6. Re-measure *throughput and latency*, not just model size. Unfused dequant can lose to fp16.
