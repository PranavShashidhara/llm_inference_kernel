# 13. Frameworks and practice

APIs change quickly, so treat the code here as the shape of the API and check the current docs.

## 1. Landscape

| Framework | Strengths | Parallelism offered |
|---|---|---|
| **PyTorch native** (`DDP`, `FSDP2`/`fully_shard`, `DTensor`, `DeviceMesh`, `torch.distributed.pipelining`, tensor-parallel API, context-parallel API) | the base layer, composable, `torch.compile` friendly | DP, FSDP, TP, PP, CP |
| **torchtitan** | clean reference for PyTorch-native 4D parallelism, Llama-style models, FP8, async TP | FSDP2 + TP + PP + CP |
| **Megatron-LM / Megatron-Core** (NVIDIA) | most optimised for large GPU clusters, interleaved PP, SP, CP, EP, FP8, distributed optimizer | TP, PP, SP, CP, EP, DP (ZeRO-1 style) |
| **NeMo / NeMo-Run** (NVIDIA) | recipes and orchestration on Megatron-Core | same |
| **DeepSpeed** (Microsoft) | ZeRO 1/2/3, ZeRO-Offload/Infinity, easy config-driven, MoE, Ulysses | ZeRO, PP, TP (basic), SP |
| **Hugging Face Accelerate / Trainer / TRL / nanotron** | easy fine-tuning, integrates DDP, FSDP, DeepSpeed. nanotron is a small 3D-parallel pretraining codebase | DP, FSDP, DeepSpeed (nanotron: 3D) |
| **Colossal-AI** | many strategies, memory management | DP, TP, PP, ZeRO |
| **JAX: `jit` + `shard_map` / GSPMD, MaxText, Levanter, Flax** | compiler-driven sharding via annotations, native on TPU | any sharding expressible by mesh axes |
| **Axolotl, LLaMA-Factory, Unsloth, torchtune** | fine-tuning recipes (LoRA, QLoRA, FSDP) | DDP, FSDP, DeepSpeed |

**Two philosophies:**
- **Explicit (Megatron):** you choose each parallelism and the library implements hand-tuned collectives and schedules. It is fastest at the extreme, but model code is tied to the framework.
- **Declarative / compiler (JAX/GSPMD, PyTorch DTensor):** you annotate tensor shardings on a device mesh and the compiler inserts collectives. It is easier to experiment, and performance depends on the compiler.

## 2. Launching: ranks, world size, process groups

Each GPU runs one process. Environment variables set by the launcher:

| Variable | Meaning |
|---|---|
| `WORLD_SIZE` | total processes |
| `RANK` | global id |
| `LOCAL_RANK` | id within the node (selects the GPU) |
| `MASTER_ADDR`, `MASTER_PORT` | rendezvous endpoint |

```bash
# single node, 8 GPUs
torchrun --standalone --nproc_per_node=8 train.py --config cfg.yaml

# multi-node (run on each node; rendezvous on the first)
torchrun --nnodes=4 --nproc_per_node=8 --rdzv_backend=c10d \
         --rdzv_endpoint=node0:29500 train.py
```

```bash
# Slurm sketch
#SBATCH --nodes=4 --ntasks-per-node=8 --gpus-per-node=8
srun python train.py       # script reads SLURM_PROCID / SLURM_LOCALID, or use torchrun inside srun
```

## 3. Minimal DDP training script

```python
import os, torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

dist.init_process_group("nccl")
local = int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(local)

model = build_model().cuda()
model = DDP(model, device_ids=[local])
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)

sampler = DistributedSampler(dataset, shuffle=True, drop_last=True)
loader  = DataLoader(dataset, batch_size=8, sampler=sampler, num_workers=4, pin_memory=True)

for epoch in range(epochs):
    sampler.set_epoch(epoch)                           # different shuffle each epoch
    for batch in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**batch).loss
        loss.backward()                                # all-reduce overlaps with backward
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)

dist.destroy_process_group()
```

## 4. FSDP2 + TP on a 2D device mesh (PyTorch-native sketch)

```python
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.distributed.tensor.parallel import (parallelize_module, ColwiseParallel,
                                               RowwiseParallel, SequenceParallel)

mesh = init_device_mesh("cuda", (dp, tp), mesh_dim_names=("dp", "tp"))

for block in model.layers:
    parallelize_module(block, mesh["tp"], {
        "attention.wq": ColwiseParallel(), "attention.wk": ColwiseParallel(),
        "attention.wv": ColwiseParallel(), "attention.wo": RowwiseParallel(output_layouts=...),
        "feed_forward.w1": ColwiseParallel(), "feed_forward.w3": ColwiseParallel(),
        "feed_forward.w2": RowwiseParallel(),
        "attention_norm": SequenceParallel(), "ffn_norm": SequenceParallel(),
    })
    fully_shard(block, mesh=mesh["dp"],
                mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32))
fully_shard(model, mesh=mesh["dp"])
model = torch.compile(model)                 # fuse pointwise ops, overlap comms
```

(Method names such as `output_layouts` and the exact module paths vary by version. See torchtitan for working, current code.)

## 5. DeepSpeed in one config

```json
{
  "train_micro_batch_size_per_gpu": 4,
  "gradient_accumulation_steps": 8,
  "bf16": {"enabled": true},
  "zero_optimization": {
    "stage": 3,
    "overlap_comm": true,
    "contiguous_gradients": true,
    "offload_optimizer": {"device": "cpu"},        // optional
    "stage3_prefetch_bucket_size": "auto"
  },
  "gradient_clipping": 1.0
}
```

```bash
deepspeed --num_gpus 8 train.py --deepspeed ds_config.json
```

## 6. Megatron-style flags (shape of a config)

```
--tensor-model-parallel-size 8   --pipeline-model-parallel-size 16
--context-parallel-size 1        --expert-model-parallel-size 1
--sequence-parallel              --num-layers-per-virtual-pipeline-stage 4   # interleaving
--use-distributed-optimizer      # ZeRO-1 style
--micro-batch-size 1  --global-batch-size 2048   # m = global / (micro × DP)
--recompute-granularity selective
--bf16 --fp8-format hybrid       # E4M3 fwd, E5M2 bwd
--overlap-grad-reduce --overlap-param-gather
```

Constraint: `global_batch = micro_batch × num_microbatches × DP`, and `num_microbatches` must be a multiple of the PP size for interleaving.

## 7. JAX / TPU view

```python
mesh = jax.sharding.Mesh(devices.reshape(dp, tp), ("data", "model"))
# annotate: weights sharded over "model", batch over "data"
spec_w = P(None, "model"); spec_x = P("data", None)
# jit-compiled function: XLA/GSPMD inserts all-reduce / all-gather automatically
```

TPUs use a 2D/3D **torus** interconnect (ICI) with large pods, so layout is a mesh-shape choice rather than node-boundary-driven. XLA overlaps collectives with compute automatically.

## 8. Post-training and RL systems (different shape of problem)

RL for reasoning and RLHF (see `../llm-methods/07-training-pipeline.md`) needs **both generation and training** in one loop, which is a distributed-systems problem of its own:

```
rollout workers (inference engine: vLLM / SGLang)  ──generate responses──▶  reward / verifier
          ▲                                                                       │
          └────── updated weights (sync) ───────  trainer (FSDP / Megatron)  ◀────┘
```

- **Generation dominates wall-clock** (long chain-of-thought), so fast inference engines are embedded.
- **Colocated ("hybrid engine"):** the same GPUs alternate between generation and training, reloading and resharding weights between a training layout (FSDP/TP) and an inference layout (TP). It saves GPUs but costs switching time (veRL, DeepSpeed-Chat).
- **Disaggregated:** separate GPU pools for rollout and training, with **weight broadcast** after each update (OpenRLHF, async RL).
- **Asynchronous / off-policy RL:** rollouts use slightly stale policies, so GPUs don't idle waiting for the longest generation, at the cost of off-policy corrections.
- **Memory:** PPO needs policy, reference, reward and value models (four copies). GRPO drops the value model.
- Frameworks: **veRL, OpenRLHF, TRL, NeMo-Aligner, AReaL, SkyRL**, and others.

## 9. Debugging distributed training

| Symptom | Likely cause |
|---|---|
| Hang at startup | rendezvous or firewall, wrong `MASTER_ADDR`, mismatched `WORLD_SIZE`, NIC selection |
| Hang mid-training | ranks calling different collectives (control-flow divergence, uneven data so one rank finishes early, a crashed rank) |
| OOM only on rank 0 | extra state (logging, checkpoint gather) on rank 0, or the `torch.load` mapping to GPU 0 |
| OOM after N steps | fragmentation, memory leak (keeping graph references, for example `loss` not `.item()`), variable sequence lengths |
| Loss differs from single GPU | wrong loss normalisation, unsynced init, dataloader duplicating data across ranks, wrong LR scaling |
| Slower with more GPUs | exposed communication, small micro-batch, stragglers, PP bubbles, an oversubscribed network |
| NaNs | fp16 without loss scaling, fp8 outliers, bad data, LR too high |
| Different results after resume | RNG or data-loader state not restored, resharding bug |

**Techniques:**
- First get correct on **1 GPU**, then 2 GPUs (`torchrun --nproc_per_node=2`), then a node, then multi-node. Compare **loss curves** across layouts. They should agree within noise.
- Unit-test parallel layers against the unsharded module (same weights, compare outputs *and gradients*).
- `torch.distributed.breakpoint()`, per-rank logging with the rank prefix, `NCCL_DEBUG=INFO`, flight recorder.
- Seed handling: same seed for init (or broadcast), different seed per rank for dropout and data.

## 10. Choosing a stack (rule of thumb)

| Situation | Choice |
|---|---|
| Fine-tuning ≤ 70B on a few GPUs | FSDP2 or DeepSpeed ZeRO-3 + LoRA/QLoRA (Axolotl, TRL, torchtune) |
| Pretraining ≤ ~30B, ≤ a few hundred GPUs | torchtitan / FSDP2 (+ TP) |
| Frontier-scale dense or MoE, thousands of GPUs, NVIDIA | Megatron-Core / NeMo |
| TPU | JAX (MaxText, Levanter) |
| RL post-training | veRL / OpenRLHF with vLLM or SGLang for rollouts |
