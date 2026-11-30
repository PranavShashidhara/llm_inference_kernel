# 15. Glossary (distributed training)

| Term | Meaning |
|---|---|
| **1F1B** | pipeline schedule alternating one forward and one backward per stage after warmup |
| **Activation checkpointing / recompute** | discard activations in forward and recompute them in backward |
| **Adam / AdamW** | adaptive optimizer with first and second moment estimates (W = decoupled weight decay) |
| **All-gather** | every rank receives the concatenation of all ranks' shards |
| **All-reduce** | sum across ranks, result on every rank |
| **All-to-all** | each rank sends a distinct chunk to every other rank (MoE dispatch) |
| **Async checkpointing** | copy state to CPU quickly, write to storage in the background |
| **Bubble** | idle time in a pipeline while stages wait for work |
| **BF16 / FP16 / FP8** | 16-bit and 8-bit floating-point formats |
| **Bucket** | group of gradients all-reduced together in DDP |
| **Busbw / algbw** | NCCL bandwidth metrics. Busbw is normalised so it is comparable to link speed. |
| **Critical batch size** | batch beyond which more samples stop reducing steps proportionally |
| **Collective** | communication op involving many ranks |
| **Context parallelism (CP)** | shard the sequence dimension across GPUs, including attention (ring and similar) |
| **DDP** | DistributedDataParallel: replicate the model, all-reduce gradients |
| **Data parallelism (DP)** | each replica processes different data, gradients are averaged |
| **DeviceMesh** | named multi-dimensional grid of GPUs (axes for DP, TP, PP, CP, EP) |
| **DiLoCo / local SGD** | many local steps between synchronisations to cut communication |
| **DualPipe** | DeepSeek's bidirectional pipeline schedule that overlaps forward, backward and all-to-all |
| **EP (expert parallelism)** | place different MoE experts on different GPUs |
| **FSDP** | fully sharded data parallel (ZeRO-3 in PyTorch) |
| **Gradient accumulation** | sum gradients over several micro-batches before stepping |
| **Gradient clipping** | rescale gradients if their global norm exceeds a threshold |
| **Gradient noise scale** | statistic estimating the critical batch size |
| **GPipe** | pipeline schedule: all forwards, then all backwards |
| **HFU / MFU** | hardware / model FLOPs utilisation. MFU counts only the useful $6ND$ FLOPs. |
| **HSDP** | hybrid sharded DP: shard within a group, replicate across groups |
| **Interleaved pipeline** | each GPU holds several non-contiguous layer chunks (virtual stages) to shrink the bubble |
| **Loss scaling** | multiply loss by a constant so FP16 gradients don't underflow |
| **Master weights** | fp32 copy of weights used for the optimizer update |
| **Micro-batch** | samples processed in one forward/backward pass on a GPU (or one pipeline unit) |
| **Muon** | optimizer that orthogonalises momentum updates of matrix parameters |
| **NCCL** | NVIDIA's GPU collective communication library |
| **NVLink / NVSwitch** | high-bandwidth intra-node GPU interconnect |
| **Node-limited routing** | MoE routing constraint bounding the nodes a token's experts span |
| **PP (pipeline parallelism)** | split layers into stages across GPUs |
| **Reduce-scatter** | sum across ranks, each rank keeps one shard of the result |
| **Ring all-reduce** | bandwidth-optimal all-reduce passing chunks around a ring |
| **Ring attention** | context-parallel attention passing K/V blocks around a ring |
| **Selective recompute** | recompute only cheap-to-recompute, memory-heavy ops (for example attention scores) |
| **SDC** | silent data corruption: wrong results from hardware without an error |
| **SP (sequence parallelism)** | in TP, shard norm, dropout and residual regions along the sequence (not the same as CP) |
| **Stage (pipeline)** | a contiguous group of layers on one GPU or group |
| **Straggler** | a slow rank that delays a synchronous step |
| **TP (tensor parallelism)** | split matrices (columns and rows) across GPUs |
| **Transformer Engine** | NVIDIA library for FP8 layers |
| **Ulysses** | sequence parallelism via all-to-all switching between sequence and head sharding |
| **WSD schedule** | warmup, stable, decay learning-rate schedule |
| **Young–Daly** | formula $\sqrt{2\delta M}$ for the optimal checkpoint interval |
| **ZeRO (1/2/3)** | shard optimizer states / + gradients / + parameters across DP ranks |
| **ZeRO-Offload / Infinity** | offload states to CPU or NVMe |
| **z-loss** | auxiliary loss penalising large softmax normaliser, for stability |
| **$\mu$P** | parametrisation allowing hyperparameter transfer across model widths |
