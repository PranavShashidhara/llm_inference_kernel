# 07. Speculative decoding

## 1. Motivation

Decode is memory-bound: one forward pass reads all the weights to emit **one** token. But verifying $\gamma$ tokens in one pass costs almost the same as generating one (the weights are read once either way, and there is spare compute). So: **guess several tokens cheaply, verify them in parallel, keep the correct prefix.**

## 2. The basic algorithm (Leviathan et al. and Chen et al., 2023)

1. A cheap **draft** distribution $q$ proposes $\gamma$ tokens $x_1..x_\gamma$ autoregressively.
2. The **target** model $p$ runs *one* forward pass over the $\gamma$ proposals (plus the context), producing $p(\cdot\mid\text{prefix},x_{<i})$ for every position.
3. Accept or reject left to right:
   - Accept $x_i$ with probability $\min\!\big(1,\ p(x_i)/q(x_i)\big)$.
   - On the first rejection at position $i$, **resample** from the corrected distribution
     $$p'(x)=\frac{\max\big(0,\ p(x)-q(x)\big)}{\sum_y \max(0,\ p(y)-q(y))}$$
     and stop.
   - If all $\gamma$ accepted, sample one **bonus token** from $p$ at position $\gamma+1$ (free, from the same pass).
4. The cache is truncated to the accepted length and the loop repeats.

**This is lossless:** the output distribution is *exactly* the target's, not an approximation. (For greedy decoding it reduces to "accept while the target's argmax equals the draft token".)

## 3. Expected speedup

Let $\alpha$ = per-token acceptance probability (assumed i.i.d.). Expected tokens produced per target pass:

$$\mathbb{E}[\text{tokens}]=\frac{1-\alpha^{\gamma+1}}{1-\alpha}$$

With cost ratio $c$ = (draft step time) / (target step time), the wall-clock speedup is:

$$\text{speedup}\approx\frac{1-\alpha^{\gamma+1}}{(1-\alpha)\,(\gamma c+1)}$$

Example: $\alpha=0.8$, $\gamma=4$, $c=0.05$: tokens $=(1-0.8^5)/0.2 = 3.36$, cost $=1.2$, speedup about 2.8×.

Intuition and limits:
- Acceptance $\alpha$ depends on how well the draft matches the target. It is high for predictable text (code, boilerplate, extraction) and low for creative text, and higher at temperature 0.
- Larger $\gamma$ gives diminishing returns ($\alpha^\gamma$ shrinks), so $\gamma$ is typically 3 to 8.
- **Big caveat at scale:** speculation spends *spare compute*. At **large batch sizes the GPU has no spare compute**, so the speedup shrinks or becomes negative. It shines for low-latency, small-batch serving.

## 4. Where do drafts come from?

| Method | Draft source | Notes |
|---|---|---|
| **Separate small model** | for example a 0.5B to 1B model from the same family sharing the tokenizer | simple, but needs its own KV cache and memory, and must match the target's distribution |
| **Prompt lookup / n-gram** | find the current suffix n-gram earlier in the prompt and copy the following tokens | free, great for summarisation, QA over documents, code edits |
| **Lookahead decoding** | Jacobi iteration generating n-grams in parallel | no extra model |
| **Medusa** | extra LM heads on the target predicting tokens $t+1..t+k$, with a **tree** of candidates verified using tree attention | needs head training. Not exactly lossless in the simple "typical acceptance" variant. |
| **EAGLE / EAGLE-2 / EAGLE-3** | a small autoregressive head that predicts the next *hidden feature* (then token) using the target's own features, with dynamic draft trees | currently among the highest acceptance rates, about 3 to 4× speedups reported |
| **MTP (multi-token prediction) heads** | heads trained with the model (DeepSeek-V3, Qwen3-Next) reused as drafters | high acceptance, since trained jointly |
| **Self-speculation / layer skipping** | draft with the model's own early layers (LayerSkip, Draft & Verify) | no extra model |
| **Suffix decoding / retrieval drafts** (REST, SuffixDecoding) | retrieve likely continuations from a corpus or earlier outputs | great for agentic and repetitive workloads |

## 5. Tree-based speculation

Instead of one chain, propose a **tree** of candidates (top-$b$ at several positions). Verify all branches in one pass using a **tree attention mask**: each node attends only to its ancestors.

- More candidates mean a higher chance that some path is accepted, at the cost of more verify tokens (compute).
- Position ids follow depth in the tree, and the mask is a custom (non-causal-triangle) pattern. The attention kernel must support an arbitrary mask.
- After verification, keep the accepted path and **compact the KV cache** accordingly.

## 6. Systems details

- **Verification batch:** target pass has $\gamma+1$ query tokens per sequence, so it is a small prefill-like step ($S=\gamma+1$, $T$ = cache length). Reuses the same kernels with the $T-S$ mask offset.
- **Rollback:** discard KV for rejected positions (truncate paged blocks), and for SSM or hybrid layers restore a state snapshot.
- **Draft cost control:** draft model should be $\lesssim$ 5 to 10% of target cost. Heads (Medusa, EAGLE, MTP) cost much less than a separate model.
- **Dynamic $\gamma$:** adapt speculation length to measured acceptance and current batch load (engines can disable speculation at high load).
- **Sampling with temperature > 0:** requires the probabilistic accept/reject rule above, with a probability tensor from both models (not only argmax).
- **Draft-target alignment:** a draft fine-tuned or distilled on the target's outputs (**DistillSpec**, EAGLE training) accepts much more.

## 7. Related ideas

- **Parallel decoding / diffusion LMs:** generate many tokens per step natively (see `llm-methods/06`).
- **Non-lossless approximations:** relaxed acceptance (typical acceptance), speculative decoding with a quality-tolerance knob.
- **Cascades / routing:** send easy queries to a small model (different from speculation, because quality can differ).

## 8. When to use it

| Situation | Verdict |
|---|---|
| Interactive, small batch, latency-sensitive | Yes: 2 to 4× possible |
| Code and structured output, long copied context | Yes, especially n-gram or suffix drafts |
| Throughput-bound at high batch | Usually no benefit or negative |
| Reasoning models with very long outputs | Yes, since decode dominates cost |
| Heavily quantized target on tiny hardware | Maybe: draft overhead may eat the gain |

## 9. Minimal pseudo-code

```python
def spec_step(target, draft, ctx, gamma):
    xs, qs = [], []
    for _ in range(gamma):                      # cheap autoregressive draft
        q = draft(ctx + xs); x = sample(q); xs.append(x); qs.append(q)
    ps = target(ctx + xs)                       # ONE target pass → gamma+1 distributions
    out = []
    for i, x in enumerate(xs):
        if random() < min(1, ps[i][x] / qs[i][x]):
            out.append(x)                       # accept
        else:
            out.append(sample(normalize(clip(ps[i] - qs[i], 0)))); return out   # reject → resample, stop
    out.append(sample(ps[gamma]))               # bonus token
    return out
```
