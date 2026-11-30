# 07. Training pipeline and methods

A modern LLM is built in stages:

```
pretraining ──▶ (continued pretraining / long-context extension) ──▶ SFT ──▶ preference / RL ──▶ (distillation, safety, tool use)
 base model                                                      instruct model            reasoning / chat model
```

## 1. Pretraining

- **Data:** trillions of tokens of web text (filtered and deduplicated), code, math, books, multilingual text, and increasingly **synthetic** data. Qwen3 reports about 36T tokens, Llama 3 about 15T, DeepSeek-V3 about 14.8T.
- **Data quality dominates.** Filtering with classifiers, deduplication, domain mixing and annealing on high-quality data at the end are major levers.
- **Objective:** next-token cross-entropy (see 01).
- **Optimiser:** AdamW is the baseline. **Muon** (orthogonalised momentum) has been adopted by some recent models (Kimi K2, as I recall). LR schedule is warmup then cosine, or **WSD** (warmup, stable, decay), which is friendly to continued training.
- **Precision:** BF16 mixed precision is standard. **FP8 training** was demonstrated at scale by DeepSeek-V3.
- **Parallelism for training:** data, tensor, pipeline, sequence and expert parallelism, plus ZeRO/FSDP sharding.
- **Multi-token prediction (MTP):** extra heads predict tokens $t+2, t+3\dots$ as an auxiliary loss (DeepSeek-V3). It densifies the training signal and the heads can later serve for speculative decoding.

### Scaling laws

Loss falls as a power law in parameters $N$ and tokens $D$:

$$L(N,D) \approx E + \frac{A}{N^\alpha}+\frac{B}{D^\beta}$$

- **Chinchilla (2022):** compute-optimal training uses about 20 tokens per parameter. Training a smaller model on **many more** tokens (Llama 3 8B saw about 15T, nearly 2000 tokens per parameter) is "over-trained" but gives a cheaper-to-serve model at the same quality, so inference cost drives the choice.
- Inference cost matters because it is paid per request forever, so small, heavily-trained models are the practical sweet spot.

### Long-context stage
After main pretraining, continue on longer sequences with scaled RoPE (see 03) and long-document data.

## 2. Supervised fine-tuning (SFT)

Train on (prompt, ideal response) pairs with the same cross-entropy loss, **masked so only response tokens count**.

- Teaches instruction following, format, chat template, tool-call syntax.
- Data: human-written, rejection-sampled from stronger models, synthetic. Quality over quantity (LIMA: about 1k excellent examples go a long way).
- **Chat template** (e.g. ChatML) wraps roles. The inference side must use the *same* template.

## 3. Preference optimisation

### RLHF (PPO)
1. Collect human preference pairs $(y_w \succ y_l \mid x)$.
2. Train a **reward model** $r_\phi$ with the Bradley–Terry loss $-\log\sigma\big(r(x,y_w)-r(x,y_l)\big)$.
3. Optimise the policy with **PPO** against $r_\phi$, with a KL penalty to the SFT model:

$$\max_\pi\ \mathbb{E}\big[r_\phi(x,y)\big]-\beta\,\mathrm{KL}\big(\pi\,\|\,\pi_{ref}\big)$$

Powerful but complex: four models in memory (policy, reference, reward, value), and it is unstable.

### DPO (Direct Preference Optimization)
Closed-form shortcut that removes the reward model and the RL loop:

$$\mathcal{L}_{DPO}=-\log\sigma\!\left(\beta\Big[\log\tfrac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)}-\log\tfrac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}\Big]\right)$$

Simple supervised-style training on preference pairs. Variants: IPO, KTO, SimPO, ORPO.

### RLAIF / Constitutional AI
Replace or augment human labels with an AI judge guided by written principles.

## 4. RL with verifiable rewards (RLVR) and reasoning models

The big shift from 2024 to 2025: for tasks with **checkable answers** (math, code with unit tests, logic puzzles), use a programmatic reward rather than a learned reward model, and run RL so the model learns to produce long **chain-of-thought**.

- **OpenAI o1 / o3** popularised "reasoning models" and test-time scaling.
- **DeepSeek-R1 (Jan 2025)** published the recipe openly. R1-Zero applied RL directly to a base model and reasoning behaviours (self-verification, backtracking, the "aha moment") emerged. R1 added a small cold-start SFT, then RL, then rejection-sampling SFT, then another RL round.
- **GRPO** (Group Relative Policy Optimization), the algorithm in R1: sample a *group* of $G$ answers per prompt, score them, and use the **group-normalised reward as the advantage**, with no value network:

$$A_i=\frac{r_i-\text{mean}(r_{1..G})}{\text{std}(r_{1..G})}$$

  then a PPO-style clipped objective plus a KL term. Variants: DAPO, Dr.GRPO, GSPO.
- **Rewards:** correctness, format (for example the answer inside tags), sometimes length shaping.
- **Test-time compute scaling:** more thinking tokens gives better accuracy, along with majority voting, best-of-$N$ with a verifier, and tree search.
- **Hybrid "thinking" models** (Qwen3, Claude's extended thinking, and others): one model supports both fast and deliberate modes, with a controllable thinking budget.
- **Process vs outcome rewards:** outcome-only rewards are simpler and have worked surprisingly well. Process reward models (step-level) can add signal but are costly to label.

Inference consequence: reasoning models emit **thousands of tokens per answer**, so decode throughput, KV memory and speculative decoding become the dominant cost. This is part of why the inference side of the field is so active.

## 5. Distillation

Train a small **student** from a large **teacher**.

- **Sequence-level (hard-label) distillation:** fine-tune the student on the teacher's generated outputs. DeepSeek distilled R1's reasoning traces into Qwen and Llama models (the R1-Distill series), which beat RL applied directly to the small models.
- **Logit (soft-label) distillation:** match the teacher's next-token distribution with a KL loss. Richer signal per token (Gemma 2/3 and Llama 3.2 small models used it).
- **Pruning plus distillation** (NVIDIA Minitron): shrink a model structurally, then recover with distillation.

## 6. Parameter-efficient fine-tuning

- **LoRA:** freeze $W$ and learn a low-rank update $W' = W + \tfrac{\alpha}{r}BA$, with $B\in\mathbb{R}^{d\times r}$, $A\in\mathbb{R}^{r\times k}$, $r\ll d$. This trains about 0.1 to 1% of parameters. The adapter can be **merged** into $W$ for zero inference overhead, or kept separate and **hot-swapped** per request (multi-LoRA serving in vLLM, S-LoRA).
- **QLoRA:** LoRA on a 4-bit (NF4) quantized frozen base, so a 65B model fine-tunes on one 48GB GPU.
- Others: DoRA, prefix and prompt tuning, adapters.

## 7. Tool use, agents, retrieval

- **Function calling:** SFT and RL on tool-call formats. The runtime parses calls, runs them and feeds results back.
- **RAG:** retrieve documents into the prompt. This is orthogonal to the model but increases prompt length (prefill cost, prefix caching matters).
- **Agentic RL:** train on multi-turn tool environments (code execution, browsing, SWE tasks). Long contexts and many turns make inference infrastructure (prefix reuse) critical.
- **MCP** (Model Context Protocol): a standard for exposing tools and data to models.

## 8. Multimodality (brief)

Vision-language models add a vision encoder (ViT, SigLIP) and a projector so image patches become "soft tokens" in the sequence. Audio is similar. Native multimodal models (Gemini, GPT-4o, Llama 4, Qwen-VL/Omni) are trained jointly. For inference this just means *more prompt tokens* and a separate encoder stage.

## 9. Safety and alignment layers

Refusal training, red-teaming, constitutional methods, classifiers on inputs and outputs, and interpretability research. This matters for deployment, but it's mostly separate from the inference-kernel concerns of this repo.

## 10. What "base" vs "instruct" vs "reasoning" checkpoints mean

| Checkpoint | Stage | Use |
|---|---|---|
| **Base** | pretraining only | completion, research, further fine-tuning. It does not reliably follow instructions. |
| **Instruct / Chat** | plus SFT and preference tuning | assistants |
| **Reasoning / Thinking** | plus RLVR | hard math, code, planning. Emits long CoT. |

The repo's `Qwen3-1.7B` is the hybrid post-trained model, so it supports thinking mode through its chat template. The reference script's raw "The capital of France is" prompt bypasses the template and just completes text.
