# 05. Pipeline parallelism (PP)

Split the model **by layers** into $p$ consecutive **stages**, one per GPU (or GPU group). Activations flow forward between stages with point-to-point sends, and gradients flow back.

```
stage 0: layers 0–7    ──act──▶  stage 1: layers 8–15  ──act──▶  stage 2: 16–23  ──act──▶  stage 3: 24–31 + loss
```

Why it is attractive: communication is **small** (only the activation tensor $b\cdot s\cdot h$ at each boundary, once per micro-batch), and it is point-to-point, so it tolerates slower **inter-node** links. That is why PP is the standard way to span nodes.

## 1. The bubble problem

If you push one batch through, only one stage works at a time, so $p-1$ of $p$ GPUs idle.

**Fix:** split the global batch into $m$ **micro-batches** and stream them through the pipeline so all stages are busy most of the time.

## 2. GPipe schedule

All forwards, then all backwards:

```
time →
S0: F0 F1 F2 F3 .  .  .  B3 B2 B1 B0
S1: .  F0 F1 F2 F3 .  .  B3 B2 B1 B0   (shifted)
S2: .  .  F0 F1 F2 F3 .  B3 ...
S3: .  .  .  F0 F1 F2 F3 B3 ...
         ^ bubble at the start and end
```

**Bubble fraction** (ideal, equal stage times, backward about 2× forward ignored for the ratio):

$$\text{bubble}=\frac{p-1}{m+p-1}\ \ \approx\ \frac{p-1}{m}\ \text{ for } m\gg p$$

So you want $m\gg p$ (for example $m\ge4p$). With $p=8$, $m=32$ the bubble is $7/39\approx18\%$.

**Memory problem:** GPipe stores activations for **all $m$ micro-batches** until backward begins. That grows with $m$, which is the opposite of what you want, so it is paired with activation recompute.

## 3. 1F1B (PipeDream-Flush, the standard)

After the pipeline fills, each stage alternates **one forward, one backward**:

```
S0: F0 F1 F2 F3 B0 F4 B1 F5 B2 F6 B3 F7 B4 B5 B6 B7
S3:             F0 B0 F1 B1 F2 B2 F3 B3 ...
```

- **Same bubble fraction as GPipe** $\frac{p-1}{m+p-1}$.
- But a stage holds activations for **at most $p$ in-flight micro-batches** (stage 0 holds the most, $p$), independent of $m$. So $m$ can be large (shrinking the bubble) without blowing up memory.
- Memory is **uneven across stages**: the first stage stores the most. Balance by giving early stages fewer layers or by adjusting recompute.

## 4. Interleaved 1F1B (virtual stages)

Give each GPU **$v$ non-contiguous chunks** of layers instead of one block (for example with 4 GPUs and 2 chunks each: GPU 0 holds layers 0–3 and 16–19, and so on).

- The bubble shrinks by about $v$: $\ \text{bubble}\approx\dfrac{p-1}{v\,m}$.
- Cost: **$v\times$ more pipeline communication** (activations cross GPUs more often), a more complex schedule, and micro-batch count must be a multiple of $p$.
- Used in Megatron-LM, where it is a significant win when communication is cheap enough.

## 5. Zero-bubble and bidirectional schedules

Backward has two parts that can be **separated**:
- **B (input-gradient):** $\partial L/\partial x$, on the critical path to the previous stage.
- **W (weight-gradient):** $\partial L/\partial W$, not needed by any other stage, so it can be **deferred** to fill bubbles.

**Zero Bubble PP (ZB-H1, ZB-H2, ZB-V):** schedule W passes to fill idle slots, getting the bubble toward zero (ZB-H2) at the cost of more memory, or a "V" layout giving zero bubble at 1F1B memory.

**DualPipe (DeepSeek-V3):** feeds micro-batches from **both ends** of the pipeline simultaneously, overlapping the forward and backward of a pair of chunks so that **all-to-all (expert) and PP communication are hidden** inside computation. It halves the bubble versus 1F1B at the price of 2× parameter copies of the pipeline's model chunks (used with small $p$ and large EP). A successor, **DualPipeV**, cuts the duplication *(as I recall)*.

**Chimera, Hanayo, BitPipe, "breadth-first"** and others are related ideas. Know the family: they all **reorder F, B and W** to fill idle time.

## 6. Splitting the model into stages

- **Balance by time, not layer count.** The first and last stages have extra work (embedding on stage 0, final norm, LM head and loss on the last). The LM head with $V\approx150$k is *heavy*, so the last stage usually gets fewer transformer layers. Megatron lets you set per-stage layer counts (`--decoder-first-pipeline-num-layers` and so on).
- **Uneven stages create stragglers:** pipeline throughput equals the slowest stage.
- **MoE layers** make stages heterogeneous (dense vs MoE layers), so balance with measured times.
- **Tied embeddings** put the same weights on the first and last stage, so their gradients must be **all-reduced between those two stages** each step.

## 7. Communication details

- Per micro-batch per boundary: $2\,b\,s\,h$ bytes forward and again backward. For $b=1,s=8192,h=8192$ that is about 134 MB each way. It is small relative to compute, and it can go over InfiniBand.
- **Overlap:** use non-blocking `isend/irecv`, and overlap sends with the next micro-batch's compute. Deadlock avoidance needs careful ordering of send and recv.
- **Batched P2P** and combining with SP (send sequence-sharded activations, so $1/t$ the volume).

## 8. Interaction with other parallelism

- **PP + DP:** each pipeline is replicated $R$ times. Gradients are all-reduced across replicas per stage, **overlapped with the last micro-batches' backward**.
- **PP + ZeRO:** ZeRO-3 and PP conflict (parameters are re-gathered every micro-batch, multiplying comm by $m$), so ZeRO-1 or 2 is used with PP.
- **PP + TP:** TP inside each stage (NVLink), PP across nodes. This is the classic combination (07).
- **PP + gradient accumulation:** micro-batches *are* the accumulation steps. $m$ = grad-accum steps.

## 9. Choosing $p$ and $m$

- Minimise $p$: just enough to fit the model (weights, optimizer and activations), because bubble $\propto p-1$ and each stage adds latency.
- Make $m\ge 4p$ if memory permits. The global batch must be at least $m\times b\times R$.
- If the global batch is capped (critical batch size, 11), you can't raise $m$ forever, which limits the usable $p$ at a given scale. This is where interleaving or zero-bubble schedules help.

## 10. Inference note

Inference PP (see `../inference/09-parallelism.md`) has no backward and no bubble problem in the same way: continuous batching keeps different requests in different stages.

## 11. Quick worked example

Model 70B, $p=8$ stages, $m=32$ micro-batches:
- 1F1B bubble: $7/39=17.9\%$.
- Interleaved with $v=2$: about $7/(2\cdot32)\approx10.9\%$ (but 2× P2P messages).
- Zero-bubble variants: toward about 0 to 5%, with more memory or complexity.
