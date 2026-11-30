# 12. Reliability, checkpointing and monitoring

At thousands of GPUs, **something is always failing.** The training system must treat failure as the normal case.

## 1. Failure arithmetic

If one GPU (and its host, NIC, cable, and so on) has mean time between failures $M$, a job spanning $N$ of them has

$$\text{MTBF}_{job}\approx\frac{M}{N}$$

Illustration: if each GPU-node component set fails once every 50,000 hours (about 5.7 years) and you run 16,384 GPUs, then $50{,}000/16{,}384\approx3$ hours between failures. Llama 3 405B's report *(as I recall)* describes on the order of **400+ unexpected interruptions over 54 days** (roughly one every 3 hours), most from hardware: GPU faults, HBM errors, NVLink and network issues, host failures. Treat the exact count as approximate.

Typical failure sources:
- **GPU:** ECC errors (uncorrectable), Xid errors, thermal throttling, fallen off the bus.
- **Network:** link flaps, IB errors, slow or bad NICs and cables, switch issues.
- **Host:** CPU, DRAM, disk, kernel panics, OOM kills.
- **Software:** NCCL hangs and timeouts, driver bugs, data-pipeline stalls, storage outages.
- **Stragglers:** not failures, but a slow node drags the whole synchronous job.

## 2. Checkpointing

A checkpoint must contain everything to resume **exactly**:
- Model parameters (and fp32 master weights), optimizer states ($m,v$, step count).
- LR scheduler state, loss-scaler or FP8 amax state.
- **RNG states** (per rank), **data-loader position** (which samples were consumed, so you neither repeat nor skip data), and the global step.

**Size:** about 16 bytes/param for full state. A 405B model is about 6.5 TB. An 8B model is about 128 GB.

### Why naive checkpointing hurts
Writing 6.5 TB synchronously to shared storage stalls every GPU for minutes. At one checkpoint per 30 minutes that is a large fraction of time.

### Techniques
| Technique | Idea |
|---|---|
| **Sharded (distributed) checkpoints** | every rank writes only its shard in parallel (`torch.distributed.checkpoint`, DCP). Aggregate bandwidth scales with ranks. |
| **Asynchronous checkpointing** | copy GPU state to pinned **CPU memory** quickly (seconds), then a background thread or process writes to storage while training continues |
| **In-memory / peer replication** | keep checkpoints in CPU RAM of the node *and a neighbour*, so a single-node failure restores from RAM without touching storage (Gemini, Meta and ByteDance systems) |
| **Tiered storage** | frequent local NVMe checkpoints, less frequent durable object-store checkpoints |
| **Resharding on load** | restore into a *different* parallel layout or GPU count (essential after losing nodes). DCP and Megatron's distributed checkpoint support this |
| **Checkpoint integrity** | checksums, atomic rename (write temp then commit), keep the last $k$ checkpoints so a corrupt one isn't fatal |
| **Model-only export** | separate bf16 "consolidated" weights for evaluation or release |

### How often? (Young–Daly)
With checkpoint cost $\delta$ (the time training is blocked) and job MTBF $M$:

$$T_{opt}\approx\sqrt{2\,\delta\,M}$$

Example: $\delta=30$ s blocked, $M=3$ h $=10{,}800$ s gives $T_{opt}\approx\sqrt{2\cdot30\cdot10800}\approx805$ s, so checkpoint about every 13 min. The expected lost work per failure is about half an interval. **Cutting $\delta$ with async checkpointing** is more valuable than tuning $T$.

## 3. Automatic recovery

- **Launcher with restart:** `torchrun` with `--max-restarts` (elastic), or Slurm requeue, or Kubernetes operators. On failure: tear down, **exclude the bad node**, restart from the latest checkpoint.
- **Health checks before (re)start:** GPU diagnostics (DCGM), NCCL all-reduce test, bandwidth check of every link, storage mount check. Quarantine bad nodes automatically.
- **Hot spares:** keep a few idle nodes ready so a failed node is replaced immediately rather than waiting for repair.
- **Elastic training:** continue with fewer replicas (shrink DP) and rejoin later. Hard with TP/PP layouts, so more common for pure DP/FSDP.
- **NCCL watchdog:** a collective that doesn't finish within the timeout aborts the job instead of hanging forever. Tune the timeout (too short kills slow starts, too long wastes time on hangs). Use the **flight recorder** to diagnose which rank deviated.
- **Goal:** minimise **time-to-recover** (detect, replace, reload, warm up). Frontier teams report over 90% effective training time even with hundreds of interruptions.

## 4. Stragglers and slow nodes

Synchronous training runs at the speed of the **slowest** rank.

- Causes: thermally throttled GPU, flaky NVLink or NIC lane running at half speed, noisy neighbour, CPU contention, background daemons, data-loader stalls, a unbalanced pipeline stage.
- Detect: record **per-rank step time or per-collective wait time** (for example log which rank arrives last at each barrier); NCCL-level timing; compare per-GPU TFLOP/s.
- Fix: swap the node out. Pre-flight benchmarks catch most.

## 5. Silent data corruption (SDC)

Hardware occasionally computes **wrong results without raising an error** (bit flips in logic or memory, defective chips). In a synchronous job it can poison gradients and weights on one rank, which then spreads through the all-reduce.

Mitigations (*partly research and internal practice*):
- Periodic **redundant recomputation** or cross-checking of results on a subset of steps.
- **Checksum / replica comparison:** DP replicas must hold *identical* weights, so periodically hash the weights per replica and compare (a mismatch means corruption or non-determinism).
- Monitor **grad-norm and loss anomalies** (a single huge gradient norm on one rank).
- Burn-in tests on new nodes, with known-answer matrix multiplies run in a loop.
- Rewind to a checkpoint that predates the anomaly.

## 6. Loss spikes and divergence

Distinguish:
1. **Hardware or data fault** (a sudden NaN or inf, a corrupted batch, a bad node): fix the source, roll back, and skip the data.
2. **Optimisation instability** (gradually rising norms, then a spike): see 11 section 7 (lower LR, QK-norm, z-loss, longer warmup, higher-precision ops).

Operational procedure:
- Auto-detect (loss > threshold × moving average, NaN, grad-norm spike), halt, then **restart from an earlier checkpoint**, optionally skipping the next $k$ batches.
- Keep **data order deterministic** by seed, so you can identify and skip a bad batch exactly.
- Keep enough older checkpoints to roll back past the point where damage began (a spike can be preceded by slow drift).

## 7. Reproducibility and determinism

Bitwise reproducibility is expensive and often not needed, but **statistical reproducibility** is. Sources of nondeterminism: atomics in kernels, all-reduce summation order, `torch.cuda` non-deterministic ops, different parallel layouts (changing TP or PP degree changes reduction order). Practical goals:
- **Same seed and same layout** gives about the same loss curve, with small floating-point differences.
- Verify a layout change (resume on a different GPU count) with a **short A/B** against the old loss trajectory.
- Offline: `torch.use_deterministic_algorithms(True)` for debugging, not production.

## 8. What to monitor

| Signal | Why |
|---|---|
| **Loss** (train, and validation on a fixed set) | progress, spikes |
| **Grad norm** (pre-clip) | the most sensitive instability indicator |
| **Learning rate, loss scale, tokens seen** | consistency |
| **MFU, tokens/s/GPU, step time** (and its variance across ranks) | efficiency, stragglers |
| **GPU memory** (allocated, reserved, peak) | leaks, fragmentation |
| **Per-layer activation absmax / RMS, weight norms, attention logit max** | numerical health (fp16/FP8) |
| **Router stats** (MoE): expert load, entropy, max-load/mean-load | collapse, imbalance |
| **Data pipeline:** dataloader wait time, queue depth | GPU starvation |
| **Hardware:** GPU temperature, power, clocks, ECC and Xid counts, NIC error counters, NVLink errors | early failure warnings |
| **Collectives:** per-collective durations and exposed communication | network issues |
| **Downstream evals** at checkpoints (benchmarks, perplexity on held-out domains) | catch silent quality problems |

Tools: Weights & Biases, TensorBoard, Prometheus + Grafana with DCGM exporter, NVIDIA Nsight, PyTorch profiler, custom dashboards. Alert on grad-norm, NaN, stragglers and ECC errors.

## 9. Data pipeline reliability

- **Deterministic, resumable sharded dataset** (Mosaic Streaming, WebDataset, Megatron's indexed datasets, or custom): knows exactly what each rank consumed.
- **Prefetching and enough CPU workers** to keep GPUs busy, and local NVMe caching for remote storage.
- **Sequence packing** (concatenate documents up to $s$ with document-boundary masks) maximises token efficiency. Shuffling and mixing across domains must be seeded and checkpointed.
- **Data quality gates:** a corrupt shard is a top cause of spikes, so validate shards and keep a blocklist.

## 10. Checklist before a big run

1. Burn-in all nodes (compute, memory, network). Quarantine outliers.
2. Run `nccl-tests` at scale. Confirm busbw per axis.
3. Do a **short run at full scale** to validate MFU, memory, restart-from-checkpoint, **resharding**, and the watchdog.
4. Set automated restart, spares, alerting and an on-call plan.
5. Decide rollback and data-skip procedures in advance.
