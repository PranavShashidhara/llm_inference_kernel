# 10. Communication: collectives, topologies and overlap

Every parallelism strategy reduces to a handful of **collective operations**. Their cost decides your efficiency. (An inference-side summary is in [`../inference/09-parallelism.md`](../inference/09-parallelism.md).)

## 1. The collectives

Let $n$ be the message size per rank (bytes) and $N$ the number of ranks.

| Collective | What it does | Used by |
|---|---|---|
| **Broadcast** | one rank's data to all | initial weights |
| **Reduce** | sum onto one rank | rare |
| **All-reduce** | sum, result on every rank | DDP gradients, TP |
| **Reduce-scatter** | sum, each rank keeps one shard of the result | ZeRO/FSDP gradients, TP+SP |
| **All-gather** | each rank contributes a shard, all get the concatenation | FSDP params, TP+SP, CP |
| **All-to-all** | rank $i$ sends a distinct chunk to every rank $j$ | MoE EP, Ulysses |
| **Send / recv (P2P)** | point to point | PP, ring CP |
| **Barrier** | synchronise | startup, checkpoints |

Identity to remember: **all-reduce = reduce-scatter + all-gather.**

## 2. Cost model (alpha-beta)

$$T(n)=\alpha+\frac{n}{\beta}$$

$\alpha$ = per-message latency (microseconds, dominated by software and network hops), $\beta$ = bandwidth. Small messages are **latency-bound**, large ones **bandwidth-bound**. Crossover size $n^*=\alpha\beta$ (for example 10 µs × 50 GB/s = 500 KB).

### Ring algorithms
Arrange ranks in a ring and pass chunks of size $n/N$ around.

| Op | Time (ring) | Data sent per rank |
|---|---|---|
| Reduce-scatter | $(N-1)\alpha+\dfrac{N-1}{N}\dfrac{n}{\beta}$ | $\tfrac{N-1}{N}n$ |
| All-gather | same | $\tfrac{N-1}{N}n$ |
| **All-reduce** | $2(N-1)\alpha+2\dfrac{N-1}{N}\dfrac{n}{\beta}$ | $2\tfrac{N-1}{N}n\approx2n$ |

Bandwidth term is **independent of $N$**, so ring all-reduce is bandwidth-optimal. But latency grows linearly with $N$, which hurts at thousands of ranks and for small messages.

### Tree algorithms
Latency grows as $\log N$ (**double binary trees** in NCCL give full bandwidth too). Preferred for large rank counts and smaller messages. NCCL picks ring, tree, or other algorithms automatically by message size and topology.

### Hierarchical collectives
Reduce within a node over NVLink, all-reduce across nodes (only one rank per node, or one per rail), then broadcast back. Cuts inter-node traffic by the GPUs-per-node factor.

### All-to-all
Each rank sends $\tfrac{N-1}{N}n$ bytes and receives the same, but as $N-1$ different messages, so it stresses **bisection bandwidth** and is sensitive to imbalance and message count.

## 3. Algorithm bandwidth vs bus bandwidth

`nccl-tests` reports:
- **algbw** $=n/t$ (what you'd naively compute).
- **busbw** $=\text{algbw}\times\text{factor}$, where the factor is $2\tfrac{N-1}{N}$ for all-reduce and $\tfrac{N-1}{N}$ for all-gather and reduce-scatter.

busbw is comparable to the hardware link speed regardless of $N$, so compare busbw to the theoretical link bandwidth to see your efficiency (typically 70 to 90% on a healthy NVLink system, lower across nodes).

## 4. Hardware topology (rough numbers)

| Link | Per-GPU bandwidth (approx.) | Scope |
|---|---|---|
| NVLink 4 (H100) | 900 GB/s total (about 450 each way) | within a node via NVSwitch |
| NVLink 5 (B200) | 1.8 TB/s total | node, and rack-scale in NVL72 |
| PCIe Gen5 x16 | about 64 GB/s each way | host to GPU |
| InfiniBand NDR / RoCE 400G | about 50 GB/s each way per NIC | between nodes (one NIC per GPU is typical) |
| Datacenter Ethernet 100–200G | 12–25 GB/s | cheaper clusters |

**The gap:** intra-node is about 10× faster than inter-node per GPU. This is why TP stays inside nodes (04) and the layout order in 07 exists.

**Rail-optimised fat-tree:** each GPU index ("rail") connects to its own leaf switch, so same-index GPUs on different nodes are one hop apart. Collectives such as DP all-reduce that connect same-rank GPUs across nodes ride a single rail. Oversubscription in upper tiers (for example 2:1) hurts all-to-all and large collectives.

**Multi-datacenter / geo-distributed training** faces 100 to 1000× lower bandwidth and higher latency, which motivates low-communication methods (local SGD, DiLoCo, see 02).

## 5. Overlapping communication with compute

Goal: communication time $\le$ the compute it overlaps with, so it is **hidden**.

| Axis | Overlap technique |
|---|---|
| DP (DDP) | bucketed all-reduce during backward (02) |
| FSDP | prefetch next layer's all-gather during the current layer's compute, async reduce-scatter of the previous layer's grads (03) |
| TP | chunked collective-matmul, fused all-gather-GEMM or GEMM-reduce-scatter (04) |
| PP | async P2P, interleaved schedules (05) |
| EP | micro-batch interleaving, DualPipe, shared-expert overlap (06) |
| CP | ring K/V passing overlaps with chunk attention (06) |

Mechanism: communication kernels run on **separate CUDA streams** (NCCL) while compute runs on the main stream.

**Caveats:**
- **Resource contention:** NCCL kernels use SMs and memory bandwidth, so overlapped compute slows a bit (typically 5 to 15%). Tools can limit NCCL's SM count (`NCCL_MAX_CTAS`, or copy-engine-based collectives).
- **Stream ordering and memory:** buffers must stay alive until the collective completes (use `record_stream` or the framework's handling) or you get corrupted data and nondeterministic crashes.
- **Priority:** give communication streams higher priority so the collective starts as soon as the data is ready.

## 6. NCCL in practice

- Backend: `torch.distributed.init_process_group("nccl")`. It is GPU-aware, topology-aware (detects NVLink and IB), and supports GPUDirect RDMA (NIC reads GPU memory directly).
- **Useful env vars:** `NCCL_DEBUG=INFO` (print topology and algorithm), `NCCL_IB_HCA` (choose NICs), `NCCL_SOCKET_IFNAME` (bootstrap interface), `NCCL_ALGO` / `NCCL_PROTO` (force ring or tree, LL or Simple), `NCCL_P2P_LEVEL`, `NCCL_NVLS_ENABLE` (NVLink SHARP), `TORCH_NCCL_ASYNC_ERROR_HANDLING`, `NCCL_TIMEOUT`, `TORCH_NCCL_TRACE_BUFFER_SIZE` (flight recorder).
- **SHARP / NVLS:** in-network reduction in NVSwitch or IB switches. The reduction happens in the switch, cutting traffic and latency for all-reduce.
- **Process groups:** one communicator per parallelism axis (TP group, PP group, DP group...). Creating many subgroups costs memory and setup time (NCCL buffers per communicator).
- **Hangs and timeouts:** the most common failure is ranks **disagreeing about which collective to call** (shape mismatch, conditional code, a rank that crashed or took a different branch). Use the **flight recorder** to see the last collectives per rank.
- **Alternatives:** Gloo (CPU), MPI, RCCL (AMD), oneCCL (Intel), custom libraries (DeepEP, NVSHMEM-based, symmetric memory in PyTorch).

## 7. Reducing communication volume

| Technique | Effect | Risk |
|---|---|---|
| Lower-precision comm (bf16, fp8) | 2 to 4× less | accumulation error (reduce in higher precision if possible) |
| Gradient accumulation | amortises DP sync | none (it is the standard) |
| HSDP | all-gathers stay in-node | less memory saving |
| ZeRO++ quantized all-gather and gradients | about 4× less cross-node | small accuracy cost |
| PowerSGD / top-k / error-feedback compression | large | convergence risk, rarely used for LLM pretraining |
| Local SGD / DiLoCo | communicate every $H$ steps | statistical efficiency loss |
| Larger per-GPU batch | better compute-to-comm ratio | memory |
| Node-limited MoE routing | bounded inter-node all-to-all | routing constraint |

## 8. Estimating communication time (recipe)

1. List collectives per step per axis, with their sizes (for example DP: $2\Psi/(tp)$ bytes of grads per GPU; TP: $b\,s\,h\cdot2$ bytes per all-reduce × 4 per layer × layers per stage × micro-batches).
2. Divide by the link's **busbw** for that axis (NVLink vs IB), and add latency terms for small messages.
3. Compare to the compute time of the overlapping region. The remainder is **exposed** time.
4. Confirm with a profiler: look for NCCL kernels on the critical path with idle compute streams.
