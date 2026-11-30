# 05. Mixture of Experts (MoE)

## 1. Idea

Replace the single FFN in a block with $N$ parallel FFNs ("experts") plus a **router**. Each token is sent to only $k$ experts. The model has many parameters (**capacity**) but each token only uses a few (**compute**).

$$y = \sum_{i \in \text{TopK}(r(x))} g_i(x)\,E_i(x),\qquad r(x)=\text{softmax}(xW_r)$$

- $E_i$: expert $i$, a normal SwiGLU FFN (usually narrower than a dense FFN).
- $g_i$: the router weights of the selected experts (re-normalised over the top-$k$ in many models).
- **Total params** $\approx$ attention + $N\cdot|E|$. **Active params** $\approx$ attention + $k\cdot|E|$.

This is why you see names like `Qwen3-30B-A3B` (30B total, 3B active) or `Mixtral 8x7B`.

## 2. Why bother

Scaling laws say quality rises with parameters *and* tokens. MoE lets you grow parameters without growing per-token FLOPs. At equal active params, MoEs beat dense models. The price is **memory**: you must hold *all* experts in GPU memory even though a token touches few.

## 3. Routing details

- **Top-k:** Mixtral top-2 of 8. DeepSeek-V3 top-8 of 256 routed. Qwen3-MoE top-8 of 128. Llama 4 uses top-1 routed plus a shared expert.
- **Router:** a linear layer $d \to N$. Some models use sigmoid scores (DeepSeek-V3) instead of softmax.
- **Token choice** (token picks experts) is standard. **Expert choice** (experts pick tokens) balances load perfectly but is awkward for causal decoding.
- **Capacity factor and token dropping:** older systems capped tokens per expert and dropped overflow. Modern ones are mostly "dropless".
- **Granularity (DeepSeekMoE):** use *many small* experts rather than a few big ones, which gives more combinations of experts per token and better specialisation.
- **Shared experts:** one or a few experts that *every* token uses (DeepSeek, Llama 4, Qwen2-MoE). They capture common knowledge so routed experts can specialise. Qwen3-MoE dropped shared experts.
- **Dense early layers:** DeepSeek-V3 keeps the first few layers dense. Routing is less useful there.

## 4. Load balancing

Without help, routers collapse onto a few favourite experts ("rich get richer"), which wastes capacity and creates stragglers in distributed serving.

**Auxiliary loss** (Switch Transformer style). With $f_i$ the fraction of tokens routed to expert $i$ and $P_i$ the mean router probability for it:

$$\mathcal{L}_{aux}=\alpha\,N\sum_{i=1}^{N} f_i\,P_i$$

It is minimised when load is uniform. Too large an $\alpha$ hurts quality.

**Aux-loss-free balancing (DeepSeek-V3):** add a per-expert *bias* to the routing score used only for top-$k$ **selection** (not for the gate weights). Increase the bias of under-used experts and decrease it for over-used ones each step. This balances load without a gradient-interfering loss. A very small sequence-level aux loss is kept as a safeguard.

**Global-batch balancing (Qwen3):** compute the balancing loss over the global batch rather than per micro-batch, which allows more expert specialisation by domain.

## 5. Training challenges

- Router instability. A **z-loss** on router logits ($\propto (\log\sum e^{z})^2$) is used to keep them small.
- Communication: **expert parallelism** needs all-to-all of tokens (see `../inference/09-parallelism.md`).
- Fine-tuning is trickier (overfitting experts, imbalance).
- Upcycling: initialise experts by copying a trained dense FFN, then continue training.

## 6. Inference implications (important for kernel work)

1. **Memory-bound at low batch.** At batch 1, a token activates only $k$ experts, but each expert's *weights* must be read. Across a batch of $B$ tokens, the number of *distinct* experts touched approaches all $N$, so the whole model's weights get read each step. Decode MoE is therefore "as memory-heavy as the total params once batch is moderate".
2. **Grouped GEMM:** tokens are sorted by expert, then run as many small GEMMs of varying size in one kernel (CUTLASS grouped GEMM, Triton fused-MoE, DeepGEMM). This is the core MoE kernel.
3. **Expert parallelism (EP)** puts different experts on different GPUs. Tokens travel via all-to-all dispatch and combine. Imbalance becomes latency. Large deployments replicate hot experts (EPLB).
4. **Routing overhead:** top-k, scatter and gather, and sorting are small but non-trivial at decode.
5. **Quantization** matters even more, because of the huge total weights (FP8/INT4 experts).
6. **Offloading:** rarely-used experts can sit in CPU RAM (useful on consumer hardware, as in llama.cpp's expert offload).

## 7. Notable MoE models (see `08` for more)

| Model | Experts (routed + shared) | Top-k | Total / active |
|---|---|---|---|
| Mixtral 8x7B | 8 + 0 | 2 | about 47B / about 13B |
| DeepSeek-V3 / R1 | 256 + 1 | 8 | 671B / 37B |
| Qwen3-30B-A3B | 128 + 0 | 8 | 30B / 3B |
| Qwen3-235B-A22B | 128 + 0 | 8 | 235B / 22B |
| Llama 4 Scout / Maverick | 16 / 128 + 1 shared | 1 | about 109B / 17B, about 400B / 17B |
| gpt-oss-120b / 20b | 128 / 32 | 4 | about 117B / about 5B, about 21B / about 3.6B |

(Counts from public model cards as I remember them. Verify before relying on them.)

## 8. MoE vs dense in one line

> Dense: every parameter works for every token. MoE: a lot of parameters exist, but each token only calls a few, so you buy quality with memory rather than FLOPs.
