# 01. Why distribute, and the memory and compute math

## 1. Notation

| Symbol | Meaning |
|---|---|
| $\Psi$ (or $N$) | number of model parameters |
| $D$ | number of training tokens |
| $N_{gpu}$ | number of GPUs |
| $b$ | micro-batch size (sequences per GPU per forward) |
| $s$ | sequence length |
| $h$ | hidden size, $L$ layers, $a$ attention heads |

## 2. What lives in GPU memory during training

Inference needs weights plus a KV cache. Training needs much more:

| Item | Mixed precision (bf16 + fp32 Adam) | Bytes per parameter |
|---|---|---|
| Parameters (bf16, used in forward and backward) | $2\Psi$ | 2 |
| Gradients (bf16) | $2\Psi$ | 2 |
| fp32 **master** weights | $4\Psi$ | 4 |
| Adam first moment $m$ (fp32) | $4\Psi$ | 4 |
| Adam second moment $v$ (fp32) | $4\Psi$ | 4 |
| **Model states total** | | **16** |
| Activations | depends on $b,s,h,L$ (see 08) | |
| Temporary buffers, fragmentation, comm buckets | | 5 to 15% |

The ZeRO paper writes this as $(2+2+K)\Psi$ with $K=12$ for Adam.

**Examples (model states only, no activations):**

| Model | Weights alone (bf16) | Model states (16 B/param) |
|---|---|---|
| 1.7B | 3.4 GB | 27 GB |
| 8B | 16 GB | 128 GB |
| 70B | 140 GB | 1.1 TB |
| 405B | 810 GB | 6.5 TB |

An 80 GB GPU cannot hold even an 8B model's states unsharded. That is the whole motivation for sharding (03) and model parallelism (04 to 06).

Variants: fp16 mixed precision is the same 16 B. Pure bf16 with bf16 optimizer state drops to about 8 B but hurts quality. 8-bit optimizers (bitsandbytes) cut $m,v$ to 1 B each. FP8 training keeps masters in higher precision (see 09).

## 3. Compute: the $6ND$ rule

For a dense decoder with $N$ parameters (excluding the embedding lookup, which is free), one token costs:

- forward: $\approx 2N$ FLOPs (one multiply-add per weight)
- backward: $\approx 4N$ FLOPs (gradient w.r.t. activations $2N$ + gradient w.r.t. weights $2N$)

$$\boxed{\text{FLOPs}_{train}\approx 6\,N\,D}$$

Refinements:
- **Attention** adds $\approx 12\,L\,h\,s$ per token (forward plus backward, QK and PV). Matters when $s\gtrsim h$ (long context).
- **Activation recomputation** re-runs the forward: $8ND$ total instead of $6ND$ (see 08).
- **MoE:** use *active* parameters $N_{act}$ in the rule, and the FLOPs shrink accordingly while memory does not.

**MFU (model FLOPs utilisation):**

$$\text{MFU}=\frac{6\,N\,\text{tokens/s}}{N_{gpu}\cdot\text{peak FLOP/s}}$$

Peak is the dense bf16 tensor-core number (for example about 989 TFLOP/s for H100 SXM, about 312 for A100). Good large-scale runs report about 38 to 55%. **HFU** (hardware FLOPs utilisation) also counts recomputation FLOPs and so is always at least the MFU.

## 4. Why not just use a bigger batch on one GPU?

You can't fit the model. And even a model that fits would be too slow:

$$\text{time}\approx\frac{6ND}{N_{gpu}\cdot\text{peak}\cdot\text{MFU}}$$

A 7B model on 2T tokens needs $8.4\times10^{22}$ FLOPs. On one A100 at 40% MFU (125 TFLOP/s) that is $6.7\times10^{8}$ s, about **21 years**. On 1024 A100s it is about 8 days. Parallelism is also how you get there in time.

## 5. The two reasons to parallelise

| Reason | Fix |
|---|---|
| **Doesn't fit** (states or activations) | shard states (ZeRO/FSDP), split the model (TP/PP/EP), cut activations (recompute, SP, CP) |
| **Too slow** | more GPUs processing more data (DP) or splitting work inside a step |

## 6. Anatomy of one training step

```
for each micro-batch:                       # repeated `grad_accum` times
    forward  : x → ... → loss               (saves activations)
    backward : ∂loss/∂activations, ∂loss/∂weights  (frees activations)
(gradient sync across data-parallel replicas)
(gradient clipping)
optimizer.step()                             # AdamW update on master weights
(zero grads, LR scheduler step)
```

Where distributed training intervenes:
- **forward and backward:** TP/PP/EP/CP communication happens *inside* the pass.
- **between backward and step:** DP gradient all-reduce (or reduce-scatter in ZeRO).
- **after step (ZeRO/FSDP):** all-gather of updated parameters.

## 7. Terminology: batch sizes

$$\text{global batch (sequences)}=b\times\text{grad\_accum}\times N_{DP}$$

$$\text{global batch (tokens)}=\text{global batch (sequences)}\times s$$

Frontier pretraining uses global batches of about 4M to 60M tokens. Details and why in 11.

## 8. Scaling efficiency vocabulary

- **Strong scaling:** fixed problem, more GPUs, so time falls (efficiency usually drops).
- **Weak scaling:** problem grows with GPUs (bigger global batch), so time per step stays flat. Pretraining is usually weak-scaled until the **critical batch size** limits it (11).
- **Scaling efficiency** $=\dfrac{\text{throughput on }n\text{ GPUs}}{n\times\text{throughput on 1 GPU}}$.
- **Exposed communication:** communication time *not* hidden under compute, and it is what eats MFU.
