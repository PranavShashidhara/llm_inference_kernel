# 14. Worked numbers

Back-of-envelope arithmetic for the formulas in 01 to 12. All figures are approximate planning numbers, so measure before committing a cluster.

Assumptions: H100 SXM peak about 989 TFLOP/s dense BF16, 80 GB HBM, 8 GPUs/node on NVLink, one 400 Gb/s (about 50 GB/s) IB NIC per GPU.

## 1. Memory: model states

16 bytes/param (bf16 params, bf16 grads, fp32 master, fp32 $m$, fp32 $v$).

| Model | $\Psi$ | 16 B/param |
|---|---|---|
| Qwen3-1.7B | 1.72 B | 27.5 GB |
| Llama-3-8B | 8.03 B | 128 GB |
| 70B | 70 B | 1.12 TB |
| Llama-3.1-405B | 405 B | 6.5 TB |

## 2. Memory per GPU under different layouts (model states only)

**8B, 8 GPUs:**

| Layout | Formula | Per GPU |
|---|---|---|
| DDP | $16\Psi$ | 128 GB (does not fit) |
| ZeRO-1 | $4\Psi+12\Psi/8$ | $32+12=44$ GB |
| ZeRO-2 | $2\Psi+14\Psi/8$ | $16+14=30$ GB |
| **ZeRO-3 / FSDP** | $16\Psi/8$ | **16 GB** |

**70B, 64 GPUs (8 nodes):**

| Layout | Per GPU |
|---|---|
| FSDP over 64 | $1120/64=17.5$ GB |
| TP 8 × FSDP 8 | each TP rank holds $\Psi/8$, FSDP over 8: $16\cdot70/(8\cdot8)=17.5$ GB (same total, but smaller all-gathers) |
| TP 8 × PP 2, ZeRO-1 DP 4 | $4\Psi/16+12\Psi/(16\cdot4)=17.5+13.1=30.6$ GB |

**405B, 16,384 GPUs with TP 8 × PP 16 × DP 128, ZeRO-1:**

$$\frac{4\Psi}{8\cdot16}+\frac{12\Psi}{8\cdot16\cdot128}=\frac{1.62\text{ TB}}{128}+\frac{4.86\text{ TB}}{16384}=12.7+0.3\approx13\text{ GB}$$

With a ZeRO-1 DP of only 8 (1,024 GPUs: TP 8 × PP 16 × DP 8) it is $12.7+4.75=17.4$ GB. Either way model states are small, and **activations dominate**, which is why recompute and PP micro-batch counts matter.

## 3. Activation memory example

Llama-3-8B-like: $h=4096$, $L=32$, $s=8192$, $b=1$. With FlashAttention (no quadratic term), per-layer about $34\,s\,b\,h$ bytes (16-bit):

$$34\times8192\times4096\approx1.14\ \text{GB/layer}\ \Rightarrow\ \approx36\ \text{GB for 32 layers}$$

- With **SP+TP 2**: about 18 GB. With **full recompute**: about $2\,s\,b\,h\cdot32=2.1$ GB saved inputs plus one layer live. With **selective recompute**, in between.
- Plus logits: $8192\times128256\times4$ B $\approx4.2$ GB fp32 (plus the softmax and gradient copies), so use chunked loss.

So 8B on 8 GPUs with FSDP ($16$ GB) + $b=1$, $s=8$k activations ($36$ GB) $\approx52$ GB plus buffers. It fits on 80 GB. At $b=2$ it needs recompute.

## 4. Compute and time: $6ND$

$$\text{time}=\frac{6ND}{N_{gpu}\cdot989\text{T}\cdot\text{MFU}}$$

| Model | Tokens | FLOPs | GPUs | MFU | Time |
|---|---|---|---|---|---|
| 1.7B | 1 T | $1.03\times10^{22}$ | 64 | 40% | 4.7 days |
| 8B | 15 T | $7.2\times10^{23}$ | 1,024 | 40% | 20.6 days |
| 405B | 15.6 T | $3.79\times10^{25}$ | 16,384 | 40% | 67.7 days |

(405B: $6\times405\text{e}9\times15.6\text{e}12=3.79\text{e}25$, divided by $16384\times989\text{e}12\times0.4=6.48\text{e}18$ FLOP/s gives $5.85\text{e}6$ s. In GPU-hours that is about 26.6M. Reported real numbers are higher *(about 31M H100-hours as I recall)* because of lower effective utilisation, restarts and extra stages like long-context extension.)

**Tokens/s/GPU at 40% MFU** ($0.4\times989\text{T}/6N$):

| Model | tok/s/GPU |
|---|---|
| 1.7B | about 38,000 |
| 8B | about 8,200 |
| 405B | about 163 |

Use these as sanity checks against your measured throughput. Far below means something is exposed (communication, bubbles, data loading, small kernels).

## 5. DDP communication vs compute

8B, bf16 gradients $=16$ GB. Ring all-reduce moves about $2\times16=32$ GB per GPU. At about 50 GB/s inter-node: about **0.64 s**.

Per-step compute with 4M-token global batch on 512 GPUs: 8,192 tokens per GPU at about 8,200 tok/s gives about **1.0 s**.

So the all-reduce **can be hidden** under the 1.0 s of compute if overlap works (bucketed, during backward, which is about 2/3 of the step). If the per-GPU batch halves, comm is **exposed**, and that is the motivation for gradient accumulation and larger micro-batches.

## 6. FSDP communication

8B, FSDP over $R$ GPUs, bf16 params: all-gather (forward) $16$ GB + all-gather (backward) $16$ GB + reduce-scatter $16$ GB $\approx48$ GB moved per GPU per step (each collective moves $\tfrac{R-1}{R}\times16$). At 50 GB/s that is about 1 s, **comparable to compute** (about 1 s for 8k tokens/GPU), so FSDP over inter-node links is borderline at that per-GPU batch. Within a node over NVLink (about 400+ GB/s effective) it is about 0.1 s, which is why **HSDP** (shard in-node, replicate across nodes) helps.

## 7. TP communication

Per layer, forward: 2 all-reduces of $b\,s\,h$ bf16 elements. For $b\,s=8192$, $h=8192$ (70B-class): $8192\times8192\times2=134$ MB per all-reduce. Ring all-reduce with $t=8$: sends about $2\times\tfrac78\times134\approx235$ MB per GPU. Over NVLink at about 350 GB/s effective: about **0.67 ms**. Layer matmul compute (forward): $24\,b\,s\,h^2/t\approx24\times8192\times8192^2/8\approx1.65$ TFLOP, at about 600 TFLOP/s effective: about **2.7 ms**. So per layer, two all-reduces are about 1.3 ms per 2.7 ms of compute if fully exposed (about 50% overhead), and only acceptable if overlapped. Over IB (50 GB/s) it would be about 5 ms per all-reduce, which makes the compute a minority, so **do not run TP across nodes.**

## 8. Pipeline bubble

| $p$ | $m$ | 1F1B bubble $\tfrac{p-1}{m+p-1}$ | Interleaved $v=2$ ($\approx\tfrac{p-1}{vm}$) |
|---|---|---|---|
| 4 | 16 | 15.8% | about 9.4% |
| 8 | 32 | 17.9% | about 10.9% |
| 16 | 16 | 48.4% | about 46.9% *(formula is approximate when $m\approx p$)* |
| 16 | 64 | 19.0% | about 11.7% |

Illustrative: with a 16M-token global batch, 8k sequences and DP 128, each replica processes $16\text{M}/8192/128\approx16$ sequences per step, so $m=16$ with $b=1$ and $p=16$ gives a very large bubble. That is why large-scale PP needs **more micro-batches per replica, smaller DP, interleaving or zero-bubble schedules**, or fewer PP stages. This is the practical tension between the critical batch size (11) and PP (05).

## 9. Checkpoint cost

| Model | Full state | Write at 100 GB/s aggregate | Write at 2 TB/s aggregate |
|---|---|---|---|
| 8B | 128 GB | 1.3 s | 0.06 s |
| 70B | 1.1 TB | 11 s | 0.56 s |
| 405B | 6.5 TB | 65 s | 3.2 s |

Real systems are slower than these ideal numbers (file-system metadata, stragglers, small writes), and async checkpointing hides most of it. Use Young–Daly (12) to pick the interval.

## 10. Rules of thumb

- **Memory:** 16 B/param states, plus activations $\approx34\,s\,b\,h$ per layer (flash, no recompute).
- **Compute:** $6ND$ FLOPs (about $8ND$ with full recompute). Aim for 40 to 55% MFU.
- **Time (days)** $\approx\dfrac{6ND}{N_{gpu}\cdot\text{peak}\cdot\text{MFU}\cdot86400}$.
- **TP inside NVLink, PP across nodes, DP/FSDP outermost.**
- **Bubble** $\approx\frac{p-1}{m+p-1}$. Keep $m\ge4p$.
- **DDP comm** $\approx 2\Psi\cdot b_g$ bytes. **FSDP comm** $\approx3\Psi\cdot b_p$. **TP comm** $\approx4\cdot b\,s\,h$ per layer.

## 11. Exercises

1. Estimate the per-GPU memory and training time for **Qwen3-1.7B on 1 T tokens with 16 GPUs**. Which parallelism would you use?
2. A 70B model on 256 H100s with a 4M-token batch and 8k sequences. Choose TP, PP, DP so that states fit and the bubble is below 15%.
3. Recompute section 7 for $t=4$ and for a GPU with 2× NVLink bandwidth. How does the exposed-communication fraction change?
4. Using the Young–Daly formula, find the best checkpoint interval if a checkpoint blocks for 5 s and MTBF is 1 hour. Then for 60 s.
