# 11. Optimizers, learning-rate schedules and large-batch training

Distributed training changes the **effective batch size**, and with it the optimization dynamics. This file covers the optimizer side. For the broader recipe see [`../llm-methods/07-training-pipeline.md`](../llm-methods/07-training-pipeline.md).

## 1. AdamW (the default)

For parameters $\theta$, gradient $g_t$, step $t$:

$$
\begin{aligned}
m_t&=\beta_1m_{t-1}+(1-\beta_1)g_t\\
v_t&=\beta_2v_{t-1}+(1-\beta_2)g_t^2\\
\hat m_t&=\frac{m_t}{1-\beta_1^t},\quad\hat v_t=\frac{v_t}{1-\beta_2^t}\\
\theta_t&=\theta_{t-1}-\eta_t\left(\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}+\lambda\,\theta_{t-1}\right)
\end{aligned}
$$

($\lambda$ = **decoupled** weight decay, applied directly to the weights rather than through the gradient.)

Typical LLM pretraining values:
- $\beta_1=0.9$, $\beta_2=0.95$ (lower than the vision default 0.999, which gives better stability at large batch and lets the optimizer track changing gradient scales).
- $\epsilon=10^{-8}$ (some use $10^{-5}$ in bf16 to avoid issues).
- weight decay $\lambda=0.1$, not applied to biases and norm gains (often to embeddings either).
- **gradient clipping** by global norm 1.0.

Memory: $m$ and $v$ cost 8 bytes/param in fp32 (01).

## 2. Gradient clipping in a distributed setting

Clipping needs the **global** gradient norm $\|g\|_2=\sqrt{\sum_{\text{all params}}g^2}$.

- Each rank computes the squared norm of its *local shard* (TP shard, ZeRO shard, PP stage).
- All-reduce (sum) across the relevant groups, then take the square root, then scale all gradients by $\min(1,\,c/\|g\|)$.
- Careful with **replicated** parameters (for example norm weights duplicated across TP ranks): count each exactly once, or you inflate the norm.
- The grad norm is also your single best health metric (see 12).

## 3. Learning-rate schedules

| Schedule | Shape | Notes |
|---|---|---|
| **Warmup + cosine decay** | linear warmup (about 0.1 to 1% of steps, or 2000 steps), cosine to about 10% of peak | the classic standard |
| **WSD** (warmup–stable–decay) | warmup, long constant plateau, short fast decay (for example the last 10 to 20%) | allows continuing training and branching off decays at any time without choosing the total length in advance (MiniCPM, DeepSeek) |
| **Linear decay to zero** | | works well with compute-optimal budgets |
| **Constant + averaging** (EMA / schedule-free) | | no decay schedule needed |

**Warmup is essential at large batch and with Adam**, because early second-moment estimates $\hat v$ are poor and large steps can destabilise. Warmup length scales roughly with how aggressive the LR is.

## 4. Batch size and learning rate

How should LR change when you scale the batch $B\to kB$ (more data-parallel replicas)?

| Optimizer | Rule | Intuition |
|---|---|---|
| **SGD** | **linear:** $\eta\to k\eta$ (Goyal et al.) | $k$ steps of size $\eta$ ≈ one step of size $k\eta$ when gradients change slowly |
| **Adam(W)** | **square-root:** $\eta\to\sqrt k\,\eta$ | Adam normalises by gradient scale, so noise-driven scaling is $\sqrt k$ |
| Large-batch tricks | LARS, LAMB (layer-wise trust ratios) | enabled BERT at batch 32k, but rarely needed for modern LLMs |

These are **starting points to tune**, not laws. The optimal LR also depends on model size (larger models need smaller LR), and **$\mu$P / hyperparameter transfer** (Maximal Update Parametrization) lets you tune on a small proxy model and transfer LR across widths.

## 5. Critical batch size

More batch gives a better gradient estimate, but there is a point beyond which extra samples don't reduce the number of steps needed.

- **Gradient noise scale** (McCandlish et al.): $B_{noise}=\dfrac{\text{tr}(\Sigma)}{\|G\|^2}$, where $\Sigma$ is the per-sample gradient covariance and $G$ the true gradient.
- Rough tradeoff: steps to reach a target loss $S(B)\approx S_{min}\left(1+\dfrac{B_{crit}}{B}\right)$ and examples $E(B)=S\cdot B\approx E_{min}\left(1+\dfrac{B}{B_{crit}}\right)$.
- **Below $B_{crit}$:** doubling $B$ nearly halves steps (perfect scaling), so more GPUs help linearly.
- **Above $B_{crit}$:** doubling $B$ barely reduces steps, so extra GPUs are mostly wasted in sample efficiency.
- $B_{crit}$ **grows during training** (as loss falls, gradients get noisier relative to the signal), so the batch is often **ramped up** (for example 4M tokens early, then 16M later, as Llama 3 did *(as I recall)*).
- Pretraining batches of roughly 4M to 60M tokens are used for large models. Larger models and datasets tolerate bigger $B_{crit}$.

**Implication for scaling out:** once your global batch hits $B_{crit}$, add GPUs via TP, PP or CP (which don't increase the batch) rather than DP.

## 6. Beyond AdamW

| Optimizer | Idea | Status |
|---|---|---|
| **Muon** | for each 2D weight matrix, orthogonalise the momentum update with a few Newton–Schulz iterations ($\approx U V^\top$ of its SVD), then apply with a scale. Adam is still used for embeddings, norms and head. | Reported about 1.5 to 2× compute efficiency in some regimes. Adopted by recent large models (Kimi K2 with a variant, *as I recall*). |
| **Shampoo / SOAP / Distributed Shampoo** | matrix preconditioners (Kronecker-factored) | stronger per-step, heavier. SOAP = Adam in Shampoo's eigenbasis. Won the AlgoPerf benchmark (Shampoo). |
| **Lion** | sign of momentum, 1 state | memory-light, mixed results at scale |
| **Adafactor** | factored second moment | memory-light, used in T5 and PaLM |
| **Sophia** | diagonal Hessian estimate | mixed |
| **Schedule-free AdamW** | removes the LR decay schedule | promising |
| **8-bit Adam** | quantised states | memory savings (09) |

**Distributed implications:** element-wise optimizers (Adam) work on any shard of a parameter. **Matrix-structured optimizers (Muon, Shampoo) need the full matrix**, so with FSDP or TP they require **gathering** the update matrix (extra communication) or a partitioned algorithm (distributed Muon assigns whole matrices to ranks, ZeRO-1 style, then all-gathers the updated weights).

## 7. Stability toolkit (for loss spikes and divergence)

- **QK-norm**, **z-loss** on output logits ($10^{-4}\cdot(\log Z)^2$), and on MoE router logits.
- **Lower peak LR**, **longer warmup**, **smaller $\beta_2$** (0.95), **grad clipping**.
- **Embedding / logit scaling** and careful init ($\mu$P-style).
- **fp32 for sensitive ops** (09).
- **Skip or rewind:** on a spike, roll back to a checkpoint a bit earlier and **skip the offending data batches** (PaLM did this), and sometimes reduce LR.
- Watch for **bad data** (a corrupted shard) as a cause, not only optimiser settings.
- **Weight decay** and **norm growth**: monitor weight norms and attention-logit magnitudes.

## 8. Practical recipe for scaling a run up

1. Tune LR, warmup and weight decay at small scale (or use $\mu$P).
2. Pick a global batch near, but not above, the estimated $B_{crit}$.
3. Scale DP to reach that batch. Use gradient accumulation to hit it with fewer GPUs.
4. Re-tune LR with the $\sqrt k$ rule as a guide. Verify that **loss curves vs tokens** match the small-scale reference.
5. Log grad norm, loss, LR and per-layer stats every step.
