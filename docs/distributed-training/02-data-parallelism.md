# 02. Data parallelism (DP)

The simplest and most widely used strategy: **replicate the whole model on every GPU, split the batch.**

## 1. The algorithm

```
GPU 0: model copy, micro-batch 0 ─┐
GPU 1: model copy, micro-batch 1 ─┤ forward+backward independently → local gradients g_r
GPU 2: model copy, micro-batch 2 ─┤
GPU 3: model copy, micro-batch 3 ─┘
            all-reduce:  g = (1/R) Σ_r g_r      ← every GPU gets the same averaged gradient
            optimizer.step()  (identical on every GPU → replicas stay identical)
```

Mathematically it is *exactly* single-GPU training with a batch $R$ times larger (the mean of per-replica mean gradients equals the mean over the whole batch, for equal micro-batch sizes and token counts).

**Invariant:** all replicas start from identical weights (broadcast from rank 0, or the same seed) and apply identical updates, so they never diverge, up to floating-point non-determinism in the reductions.

## 2. Communication cost

Gradient volume is $\Psi$ values. A **ring all-reduce** moves per GPU:

$$2\,\frac{R-1}{R}\,\Psi\,b_g\ \ \text{bytes}\ \approx 2\Psi b_g$$

($b_g$ = gradient bytes per element, 2 for bf16 or 4 for fp32 grads.) It is essentially **independent of the number of replicas** $R$, which is why DP scales so well in bandwidth terms. Time $\approx 2\Psi b_g/\text{BW}$ plus latency terms.

Example: 8B model, bf16 grads (16 GB) over 50 GB/s per-GPU effective network gives about 0.64 s of all-reduce per step. If a step's compute takes 5 s, that's fine **if overlapped** (below).

An all-reduce equals a **reduce-scatter** followed by an **all-gather** (each moves $\tfrac{R-1}{R}\Psi b_g$). ZeRO exploits that split (03).

## 3. Overlapping communication with backward

Backward produces gradients **layer by layer, from the last layer to the first**. Don't wait for all of them.

**Bucketing (PyTorch DDP):**
- Gradients are grouped into **buckets** (default 25 MB) in reverse parameter order.
- When all grads in a bucket are ready (autograd hook fires), launch an **asynchronous** all-reduce on a separate CUDA stream while backward continues on earlier layers.
- By the end of backward most communication is already done. Only the last bucket is exposed.

Tuning notes:
- Too-small buckets mean many small, latency-bound collectives. Too-big means less overlap.
- Parameters that don't receive gradients (conditionally used layers) need `find_unused_parameters=True` (slower) or restructuring, otherwise DDP hangs waiting.
- Use `no_sync()` during gradient accumulation (below).

## 4. Gradient accumulation

Want a bigger effective batch than fits in memory? Run several micro-batches, **summing gradients locally**, and sync once:

```python
for i, batch in enumerate(loader):
    ctx = model.no_sync() if (i + 1) % accum != 0 else nullcontext()   # skip all-reduce except on last
    with ctx:
        loss = model(batch).loss / accum          # scale so the sum is a mean
        loss.backward()
    if (i + 1) % accum == 0:
        clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
```

- Communication is amortised over `accum` micro-batches, and it is the standard way to reach large global batches on limited GPUs.
- Keep the **loss normalisation** correct. With variable-length or masked sequences, divide by the total number of *valid tokens* across all micro-batches and ranks, not a naive per-micro-batch mean.

## 5. What DP cannot do

- **Memory doesn't shrink:** every GPU holds all 16 bytes per parameter. DP alone caps model size at what one GPU holds (about 1 to 3B params on 80 GB with reasonable activations). Sharding (03) or model parallelism (04 to 06) lifts that.
- **Batch size grows with $R$:** past the critical batch size, extra replicas give diminishing returns in *sample efficiency* (11).

## 6. DDP internals and gotchas (PyTorch)

- `torch.nn.parallel.DistributedDataParallel` wraps the module. At construction it **broadcasts** parameters and buffers from rank 0.
- **BatchNorm** buffers aren't relevant to LLMs, but **dropout RNG** is per-rank (so replicas see different masks, which is fine).
- **Data loading:** use a `DistributedSampler` (or a streaming dataset sharded by rank) so each rank sees *different* data, and set the epoch seed so shuffling differs per epoch. Duplicated data across ranks silently shrinks the effective batch.
- **Determinism:** all-reduce order can vary, so results may differ in the last bits between runs.
- **Static graph** (`static_graph=True`) lets DDP optimise bucket ordering when the graph doesn't change.
- **Gradient compression** (PowerSGD, fp16/bf16 comm hooks): reduces volume at some quality risk. Communicating gradients in bf16 while keeping the optimizer in fp32 is the common safe choice.
- Reduce in **fp32** when possible for numerical safety. Many stacks reduce in bf16 for speed (a known subtle source of divergence at huge $R$).

## 7. Hierarchical and local-update variants

- **Hierarchical all-reduce:** reduce inside each node over NVLink first, then across nodes over the network, then broadcast back. Cuts inter-node traffic by the GPUs-per-node factor.
- **Local SGD / DiLoCo / Federated averaging:** each replica (or island of GPUs) takes many local steps, then averages parameters (or applies an outer optimizer to the averaged *delta*). It trades communication frequency for some statistical efficiency, which is useful over slow links (cross-datacenter, decentralised training). DiLoCo and its streaming variants have reported training with orders of magnitude less communication *(research area, check current results)*.
- **Asynchronous SGD** (parameter servers): historical. Stale gradients hurt, and synchronous DP dominates for LLMs.

## 8. When DP is enough

| Situation | Choice |
|---|---|
| Model states plus activations fit on one GPU (small models, fine-tuning with LoRA) | plain DDP |
| Slightly too big | DDP plus activation checkpointing, then ZeRO-1/2 |
| Clearly too big | FSDP/ZeRO-3 and/or TP/PP (03 to 07) |
