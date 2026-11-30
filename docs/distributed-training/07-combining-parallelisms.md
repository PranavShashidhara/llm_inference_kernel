# 07. Combining parallelisms: 3D, 4D and 5D layouts

Real large runs use several axes at once. This file covers how they fit together and how to pick a layout.

## 1. The axes

| Axis | Letter | Shards | Per-step comm | Needs |
|---|---|---|---|---|
| Data parallel (+ ZeRO/FSDP) | DP (or FSDP) | batch (and states) | grad reduce-scatter or all-reduce, param all-gather | any network |
| Tensor parallel (+ SP) | TP | matmuls, activations | 4 all-reduce-equivalents per layer | **NVLink** |
| Pipeline parallel | PP | layers | small P2P | tolerates slower links |
| Context parallel | CP | sequence | K/V ring or all-gather | fast links preferred |
| Expert parallel | EP | MoE experts | all-to-all, 4 per MoE layer | fast links and good all-to-all |

Total GPUs:

$$N_{gpu}=\text{TP}\times\text{CP}\times\text{PP}\times\text{DP}\quad(\text{EP carves out of DP×CP×TP for the MoE layers})$$

## 2. Device mesh: mapping axes onto hardware

Order the axes from **most communication-hungry (innermost, closest hardware)** to **least (outermost)**:

```
innermost ──────────────────────────────────────────────▶ outermost
   TP   →   CP   →   (EP)   →   PP   →   DP / FSDP
 NVLink    NVLink/   NVLink+IB  IB, P2P   IB, can be oversubscribed
 (intra-   rail      within     (small    (overlappable with
  node)    local     pod        msgs)     backward)
```

Example: 16,384 GPUs = TP 8 × CP 1 × PP 16 × DP 128 (a configuration reported for Llama 3 405B at 8k context *(as I recall; verify in the Llama 3 paper)*).

- **TP = 8** fills one 8-GPU NVLink node.
- **PP** spans nodes. Adjacent stages are placed on adjacent nodes in the network.
- **DP** is outermost, and its gradient reduction overlaps with the backward pass.
- In PyTorch, express this as `init_device_mesh("cuda", (dp, pp, cp, tp), mesh_dim_names=(...))` and take sub-meshes for each collective.

## 3. A decision procedure

Start from the model and cluster, then add parallelism only as needed (each axis costs efficiency):

1. **Does it fit with FSDP/ZeRO-3 + activation recompute on all GPUs?** If yes and MFU is acceptable, stop. This is the simplest and robust up to a few tens of billions of parameters and hundreds of GPUs.
2. **Per-GPU batch too small to hide all-gathers, or too many ranks in the FSDP group?** Use HSDP (shard in-node, replicate across nodes), or add TP.
3. **Still doesn't fit or MFU is low?** Add **TP up to the NVLink domain size** (typically 8).
4. **Still doesn't fit (very large models)?** Add **PP** across nodes. Use enough micro-batches and interleaving, with ZeRO-1 for DP.
5. **Long context (> 32k)?** Add **CP**.
6. **MoE?** Add **EP**, and decide on dense-layer layouts separately.
7. Pick the **micro-batch size** as large as memory permits, and set gradient accumulation to reach the global batch.

## 4. Memory per GPU under a layout (model states)

With ZeRO-1 across DP, TP $t$, PP $p$ (dense model, parameters evenly split):

$$M_{states}\approx\underbrace{\frac{2\Psi}{tp}}_{\text{bf16 params}}+\underbrace{\frac{2\Psi}{tp}}_{\text{grads}}+\underbrace{\frac{12\Psi}{tp\cdot d}}_{\text{optimizer, sharded over DP }d}$$

Activations: $\propto\dfrac{L}{p}\cdot\dfrac{b\,s\,h}{t\cdot c}\times$(in-flight micro-batches, up to $p$ in 1F1B).

Check feasibility by computing this before launching. See `14-worked-numbers.md` for a table.

## 5. Interactions and conflicts

| Combination | Notes |
|---|---|
| FSDP + TP | works well (2D). Standard in torchtitan. FSDP shards over the DP axis, TP over the TP axis. |
| FSDP/ZeRO-3 + PP | conflict: params re-gathered every micro-batch. Use ZeRO-1/2 with PP. |
| TP + SP | always together. |
| TP + CP | both shard activations. They compose, but CP shards the *sequence for attention*, while SP shards only non-matmul regions. |
| EP + TP | TP for attention and dense layers, EP for experts. Group sizes need to line up (EP group often = TP × DP slice). |
| PP + EP | DeepSeek-V3 style: stages with EP all-to-all inside, DualPipe overlaps it. |
| DP + CP | gradient reduction spans both, since CP ranks hold identical weights. |

## 6. Two reference recipes (from public reports, *as I recall*)

**Llama 3 405B (Meta):** about 16k H100s, 4D parallelism (TP, CP, PP, DP/FSDP), bf16, global batch of about 16M tokens (ramped up from smaller), 8k context first and 128k in a late stage with CP. MFU of about 38 to 43% BF16 reported. They tuned the PP schedule to be **flexible about micro-batch counts** and balanced the first and last stages.

**DeepSeek-V3 (671B MoE):** 2048 H800s, FP8 mixed precision, **PP 16 + EP 64 + ZeRO-1 DP, no TP**, DualPipe, custom all-to-all kernels with node-limited routing, about 2.79M GPU-hours total. The "no TP" choice was made to avoid latency-critical TP communication on bandwidth-limited H800s and because MLA and fine-grained experts favour EP.

Take-away: **the best layout depends on the model architecture and the interconnect**, not a universal formula.

## 7. Scaling pitfalls

- **Stragglers:** one slow GPU, NIC or imbalanced stage slows the whole job. Monitor per-rank step time.
- **Network topology:** rail-optimised fat-trees favour DP all-reduce across the same-rank GPUs on different nodes. Place PP neighbours topologically close.
- **Global batch cap:** adding DP ranks increases global batch, which has limits (11), so at some point you must add TP, PP or CP instead of DP to use more GPUs.
- **Small matmuls:** high TP shrinks per-GPU GEMMs and lowers efficiency. Balance TP against the hidden size.
- **Checkpointing and restart:** layouts must be **reshardable** when GPU counts change after failures (12).

## 8. Profiling a layout

1. Measure **tokens/s/GPU** and compute MFU (01).
2. Use the PyTorch profiler or Nsight to see **exposed communication** per axis (time in NCCL kernels not overlapped).
3. Check **bubble**, **memory high-water marks per stage**, and **step-time variance across ranks**.
4. Change one axis at a time. Typical tuning knobs: micro-batch size, TP degree, number of virtual PP chunks, recompute granularity, bucket sizes, overlap flags.
