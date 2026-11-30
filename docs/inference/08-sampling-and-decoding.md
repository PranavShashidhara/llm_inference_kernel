# 08. Sampling and decoding strategies

The model outputs **logits** $z\in\mathbb{R}^V$ for the next token. A decoding strategy turns them into a token. This runs every step, so it must be cheap.

## 1. From logits to a token

$$P(v)=\text{softmax}(z/\tau)_v=\frac{e^{z_v/\tau}}{\sum_u e^{z_u/\tau}}$$

`qwen3_ref.py` uses **greedy**: `argmax(logits[-1])`. Only the **last position's** row is needed. Computing logits for all $S$ prompt positions at prefill wastes $S\cdot V\cdot d$ FLOPs and an $S\times V$ buffer (huge for 150k vocab). Real engines apply the LM head only to the last token of each sequence.

## 2. Core methods

| Method | Rule | Effect |
|---|---|---|
| **Greedy** | $\arg\max z$ | deterministic, repetitive, best for factual or code |
| **Temperature $\tau$** | divide logits by $\tau$ | $\tau\to0$ greedy, $\tau=1$ model's distribution, $\tau>1$ flatter or more random |
| **Top-$k$** | keep the $k$ highest-prob tokens, renormalise | caps the tail, but a fixed $k$ is crude |
| **Top-$p$ (nucleus)** | keep the smallest set whose cumulative probability $\ge p$ | adaptive set size |
| **Min-$p$** | keep tokens with $P(v)\ge p_{min}\cdot P_{max}$ | threshold scales with confidence, so it is robust at high temperature |
| **Typical sampling** | keep tokens whose surprisal is near the entropy | favours "typical" rather than most-likely tokens |
| **Top-$n\sigma$, $\eta$/$\epsilon$-sampling, Mirostat** | other adaptive truncations or perplexity control | niche |

Usual order of operations: penalties, temperature, top-k, top-p, min-p, then a multinomial draw.

## 3. Repetition control

- **Repetition penalty** (CTRL): for tokens already seen, $z_v\leftarrow z_v/\rho$ if $z_v>0$ else $z_v\cdot\rho$.
- **Presence penalty:** subtract a constant from seen tokens' logits.
- **Frequency penalty:** subtract $c\cdot\text{count}(v)$.
- **No-repeat n-gram**, **DRY** (penalise continuing repeated sequences).
- Needs per-sequence token counts on the GPU, a small extra state.

## 4. Other logit processors

- **Logit bias:** add a fixed offset to chosen token ids (ban or favour).
- **Stop conditions:** EOS id, stop strings (must handle strings spanning tokens), max tokens.
- **Min-tokens / ignore-EOS** for benchmarking fixed output lengths.
- **Logprobs:** return $\log P$ of the chosen and top-$n$ tokens (for evals, calibration, RAG confidence).
- **Seeded sampling** for reproducibility.

## 5. Beam search and friends

- **Beam search:** keep the $b$ highest-scoring partial sequences (by sum of log-probs, often length-normalised), expanding each per step.
  - Good for translation and summarisation. **Bad for open-ended chat** (bland, repetitive).
  - Inference cost: $b$ sequences share a prefix, so it needs copy-on-write KV (see 04).
- **Parallel sampling** ($n$ completions per prompt, best-of-$n$), **self-consistency** (majority vote over sampled reasoning chains).
- **Contrastive decoding:** subtract a small model's logits from a large model's to reduce generic text.
- **Classifier-free guidance, watermarking** (green-list logit bias), and **DoLa** (contrast early vs late layers) are further logit-level techniques.

## 6. Structured / constrained decoding

Force output to match a grammar (JSON schema, regex, CFG, tool-call format).

**Method:** at each step compute the set of tokens that keep the output *valid*, then **mask all other logits to $-\infty$** before sampling.

- Grammar compiled into an **FSM** (regex) or a **pushdown automaton** (CFG). Tokens are checked by walking their characters through the automaton.
- **Token-level precomputation:** since vocab is about 150k tokens, naive checking each step is too slow. Engines precompute per-state masks (Outlines, XGrammar, llguidance, lm-format-enforcer), caching the "context-independent" tokens and checking only the few context-dependent ones at runtime. This brings overhead to a small fraction of a step.
- Pitfall: **tokenization vs grammar boundaries.** A token may span several grammar terminals. The model's preferred tokenisation of a string may differ from the grammar's.
- Constraints can **reduce quality** when they forbid the model's natural phrasing. Prompting the model about the schema too helps. Reasoning models often emit thinking *first*, then constrain only the final answer.
- Used for: JSON mode, function calling, SQL, code grammars.

## 7. Sampling on GPU: implementation notes

- Fuse temperature, penalties, top-k/p and sampling into a few kernels. Avoid copying $[B,V]$ logits to the CPU.
- **Top-$k$/top-$p$ require sorting or selection over $V$:** use radix-select or bitonic top-k, or the rejection-sampling / pivot-search approach (FlashInfer) that avoids a full sort.
- **Gumbel-max trick:** sample from softmax *without computing softmax*: $\arg\max_v\,(z_v/\tau+g_v)$ with $g_v=-\ln(-\ln u_v)$, $u_v\sim U(0,1)$. It is parallel and sort-free. A variant uses exponentially-distributed noise: $\arg\max_v\,P(v)/E_v$, $E_v\sim\text{Exp}(1)$.
- Per-sequence parameters (different temperature or top-p per request) mean sampling kernels take **per-row parameter tensors**.
- Determinism: batch-size-dependent reduction orders and non-associative fp math mean *the same seed can yield different text* under different batching, which is a classic reproducibility gotcha. "Batch-invariant kernels" are a recent response.
- fp16 logits: compute log-softmax in fp32. Large vocab means large intermediate memory ($B\times V\times 4$ B).

## 8. Choosing settings (rule of thumb)

| Task | Suggested |
|---|---|
| Code, math, extraction | greedy or $\tau\approx0$ to $0.3$ |
| General chat | $\tau\approx0.6$ to $0.8$, top-$p$ about $0.9$ to $0.95$ |
| Creative writing | $\tau\approx0.9$ to $1.1$, min-$p$ about $0.05$, mild penalties |
| Reasoning models | follow the model card (for example Qwen3 thinking: $\tau=0.6$, top-$p=0.95$, top-$k=20$, and **avoid pure greedy**, which can cause endless repetition) |

## 9. Greedy vs sampling in testing

Use **greedy** to check kernel correctness against the reference: outputs should match token-for-token for a while, but fp16 near-ties may eventually flip a token. Prefer comparing **logits** (max abs error, top-1 agreement, KL divergence) over comparing generated text.
