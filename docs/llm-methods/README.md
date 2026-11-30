# LLM methods and model families

A reading guide to how modern LLMs are built: architecture choices, training recipes, and the major model families.

> **Snapshot caveat.** This is written from my training knowledge, which has a cutoff. The *techniques* here are stable. The *"latest model"* details (names, sizes, benchmark claims) go stale fast. Treat `08-model-families.md` as a map of ideas and check each model's `config.json` or tech report for exact numbers. Where I'm less certain, the text says so.

## Reading order

| # | File | Answers |
|---|---|---|
| 01 | [transformer-foundations](01-transformer-foundations.md) | What is the baseline decoder-only Transformer? Tokenization, embeddings, the block, parameter counting. |
| 02 | [attention-variants](02-attention-variants.md) | MHA vs MQA vs GQA vs MLA, sliding window, sparse and linear attention, attention sinks, QK-norm. |
| 03 | [positional-encodings](03-positional-encodings.md) | Sinusoidal, learned, RoPE, ALiBi, and how context is extended (NTK, YaRN). |
| 04 | [normalization-and-activations](04-normalization-and-activations.md) | LayerNorm vs RMSNorm, pre vs post norm, GELU vs SwiGLU. |
| 05 | [mixture-of-experts](05-mixture-of-experts.md) | Sparse MoE: routing, load balancing, shared experts, why total and active params differ. |
| 06 | [alternative-architectures](06-alternative-architectures.md) | State-space models (Mamba), RWKV, linear attention, hybrids, diffusion LMs. |
| 07 | [training-pipeline](07-training-pipeline.md) | Pretraining, scaling laws, SFT, RLHF, DPO, GRPO, RLVR, reasoning models, distillation, LoRA. |
| 08 | [model-families](08-model-families.md) | GPT, Llama, Qwen, DeepSeek, Mistral, Gemma and others compared, with a config table. |
| 09 | [glossary](09-glossary.md) | One-line definitions. |

Companion folder: [`../inference/`](../inference/README.md), which covers how these models are *run* (KV cache, batching, quantization, speculative decoding, and so on).

## The one-page mental model

```
text ──tokenizer──▶ token ids ──embedding──▶ x ∈ R^{S×d}
        repeat L times:   x ← x + Attention(Norm(x))     # mixes information across positions
                          x ← x + FFN(Norm(x))           # transforms each position independently (MoE here in sparse models)
x ──final norm──▶ ──LM head──▶ logits ∈ R^{S×V} ──sampling──▶ next token
```

Almost every "new LLM method" is a change to one box of that diagram:

| Box | Changes people make | File |
|---|---|---|
| Attention | fewer KV heads (GQA), compressed KV (MLA), local windows, linear or sparse variants | 02 |
| Positions | RoPE and its long-context extensions | 03 |
| Norm and activation | RMSNorm, QK-norm, SwiGLU | 04 |
| FFN | route to a few experts (MoE) | 05 |
| Whole block | replace attention with SSM or linear recurrence, or mix both | 06 |
| Training | data, scaling, RL for reasoning, distillation | 07 |

## Where the repo's reference model sits

`python/tinyinfer/models/qwen3_ref.py` is a **dense, GQA, RoPE, RMSNorm, SwiGLU, QK-norm** decoder. That is the "modern standard dense recipe". The math for it is in [`../qwen3-ref-forward-math.md`](../qwen3-ref-forward-math.md).
