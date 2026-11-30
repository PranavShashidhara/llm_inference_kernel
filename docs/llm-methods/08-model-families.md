# 08. Model families: what each one contributed

> **Staleness warning.** Details are from my knowledge and some of the newest models may be missing or described only loosely. Open the model's `config.json` and tech report for exact numbers. Rows marked *(approx.)* I'm not fully certain of.

## 1. Timeline of ideas

| Year | Milestone | Why it mattered |
|---|---|---|
| 2017 | Transformer ("Attention Is All You Need") | the architecture |
| 2018 | GPT-1, BERT | pretrain then fine-tune |
| 2019 | GPT-2 | scale and zero-shot generalisation |
| 2020 | GPT-3 (175B), scaling laws | in-context learning |
| 2022 | Chinchilla, InstructGPT, ChatGPT | compute-optimal training, RLHF to product |
| 2023 | LLaMA 1/2, Mistral 7B, Mixtral | strong open weights, GQA, sliding window, open MoE |
| 2024 | Llama 3, Qwen2/2.5, Gemma 2, DeepSeek-V2/V3, o1 | data scale, MLA and fine-grained MoE, reasoning models |
| 2025 | DeepSeek-R1, Qwen3, Llama 4, Gemma 3, gpt-oss, Qwen3-Next, Kimi K2 | open reasoning via RL, hybrid thinking, MoE everywhere, hybrid linear attention |

## 2. The "standard dense recipe" (what Llama 2/3, Qwen, Mistral share)

decoder-only, **pre-norm RMSNorm**, **RoPE**, **GQA**, **SwiGLU**, no biases (or QKV-bias only), BPE tokenizer 100k+, and long-context extension by RoPE scaling. A model's *differences* are mostly data, sizes and post-training.

## 3. Families

### GPT (OpenAI)
GPT-2/3 were dense MHA with learned positions. Later models (GPT-4 and onward) are closed. GPT-4 is widely reported (unofficially) to be MoE. **gpt-oss-20b/120b** (2025) are open-weight MoE models using alternating local and full attention, GQA, RoPE with YaRN extension, learned attention sinks, MXFP4-quantized MoE weights, and a configurable reasoning effort.

### Llama (Meta)
- **Llama 1/2:** established the standard recipe. Llama 2 70B introduced GQA.
- **Llama 3 / 3.1 / 3.2 / 3.3:** 128k vocab, 15T tokens, GQA everywhere, RoPE $\theta=5\times10^5$, 128k context in 3.1, small 1B/3B models (pruned and distilled), vision variants.
- **Llama 4 (2025):** first Meta MoE. Scout (16 experts, about 109B total, 17B active, advertised 10M context) and Maverick (128 experts, about 400B total, 17B active). It is natively multimodal and uses interleaved RoPE and no-position (iRoPE) layers.

### Qwen (Alibaba)
- **Qwen2 / 2.5:** dense 0.5B to 72B, QKV bias, GQA, 128k via YaRN, strong code and math variants.
- **Qwen3 (2025):** dense 0.6B, 1.7B, 4B, 8B, 14B, 32B and MoE 30B-A3B, 235B-A22B. Changes from 2.5: **QK-norm** replaces QKV bias, hybrid thinking and non-thinking modes in a single model, trained on about 36T tokens in 119 languages, MoE with 128 experts and top-8, global-batch load balancing, no shared experts. Qwen3-1.7B (the repo's model): 28 layers, $d=2048$, 16 Q heads, 8 KV heads, $d_h=128$, tied embeddings, 32k native context.
- **Qwen3-Next (as I recall):** 80B-A3B hybrid with Gated DeltaNet plus gated attention, high-sparsity MoE, MTP.
- Also Qwen-VL / Omni (multimodal), Qwen-Coder.

### DeepSeek
- **V2 (2024):** introduced **MLA** and DeepSeekMoE.
- **V3 (Dec 2024):** 671B total, 37B active, 61 layers, MLA, 256 routed plus 1 shared experts (top-8), aux-loss-free balancing, **multi-token prediction**, **FP8 training**, and about 2.8M H800 GPU-hours (very cheap for its size).
- **R1 (Jan 2025):** the V3 base plus RL (GRPO). It is open, MIT-licensed, and sparked the open reasoning wave. It also shipped distilled 1.5B to 70B variants on Qwen and Llama.
- **V3.1 / V3.2 (as I recall):** hybrid thinking mode and **DeepSeek Sparse Attention** for cheaper long context.

### Mistral
- **Mistral 7B:** sliding-window attention plus GQA, which beat Llama 2 13B.
- **Mixtral 8x7B / 8x22B:** open MoE, top-2 of 8.
- Later: Mistral Small/Medium/Large, Codestral, Pixtral (vision), Magistral (reasoning), and Mistral 3 releases *(approx.)*.

### Gemma (Google)
- **Gemma 2:** local and global alternation, logit soft-capping, sandwich norms, distillation.
- **Gemma 3:** 1B to 27B, **5:1 local:global** layers with small window (about 1k), 128k context, 256k vocab, multimodal, QK-norm, and aggressive QAT (quantization-aware training) releases. A Gemma 3n variant targets on-device.
- Gemini (closed) is the sibling frontier family, natively multimodal with very long context.

### Claude (Anthropic)
Closed weights. Public information on architecture is minimal, and its public emphasis is on safety methods (Constitutional AI), long context, tool use and agentic coding, and extended thinking. Nothing in this doc can be said about its internals.

### Phi (Microsoft)
Small models trained on heavily curated and synthetic "textbook-quality" data (Phi-3/4, Phi-4-reasoning). It shows the data-quality lever.

### Others worth knowing
- **OLMo (AI2):** fully open data, code and checkpoints. Good for research.
- **Kimi K2 (Moonshot):** about 1T-parameter MoE, uses MLA, trained with Muon, strong agentic tuning.
- **GLM-4.x (Zhipu), MiniMax-M-series, Yi, InternLM, Command R (Cohere), Falcon, Granite (IBM), Nemotron (NVIDIA), SmolLM (HF), Grok (xAI).**
- **Embedding and reranker models** (Qwen3-Embedding, BGE, E5) are encoder-style or decoder-derived and used for retrieval.

## 4. Config comparison (dense and MoE, from public configs as I remember them)

| Model | Layers | $d$ | Q heads | KV heads | $d_h$ | FFN dim | Vocab | Notes |
|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | 28 | 2048 | 16 | 8 | 128 | 6144 | 151936 | tied emb, QK-norm |
| Qwen3-8B | 36 | 4096 | 32 | 8 | 128 | 12288 | 151936 | untied |
| Llama-3.1-8B | 32 | 4096 | 32 | 8 | 128 | 14336 | 128256 | $\theta=5\times10^5$ |
| Llama-3.1-70B | 80 | 8192 | 64 | 8 | 128 | 28672 | 128256 | |
| Mistral-7B | 32 | 4096 | 32 | 8 | 128 | 14336 | 32000 | window 4096 |
| Gemma-3-27B | 62 | 5376 | 32 | 16 | 128 | 21504 | 262144 | 5:1 local/global *(approx.)* |
| DeepSeek-V3 | 61 | 7168 | 128 | MLA | 128 | 18432 dense / 2048 per expert | 129280 | 671B / 37B |

**Use the table to estimate KV size**, per token $= 2\,L\,H_{kv}\,d_h\cdot\text{bytes}$:
- Qwen3-1.7B fp16: $2\cdot28\cdot8\cdot128\cdot2 = 114{,}688$ B, about **112 KiB/token**.
- Llama-3.1-8B fp16: $2\cdot32\cdot8\cdot128\cdot2 = 131{,}072$ B, **128 KiB/token** (so a 128k context is about 16 GiB for one sequence).
- Llama-3.1-70B fp16: $2\cdot80\cdot8\cdot128\cdot2$ = 327,680 B, **320 KiB/token**.

## 5. Choosing a model (practical)

| Goal | Look at |
|---|---|
| Learn and debug a runtime | small dense: Qwen3-0.6B/1.7B, Llama-3.2-1B/3B |
| Local chat on a laptop | Qwen3-4B/8B, Gemma 3, Llama 3.x 8B in 4-bit |
| Best open reasoning | Qwen3-thinking, DeepSeek-R1/V3.x, gpt-oss, Kimi K2 *(check current leaderboards)* |
| Long context cheap | hybrids (Qwen3-Next), MLA models, Gemma 3 |
| Code | Qwen-Coder, DeepSeek-Coder/V3, Codestral |
| Max throughput per dollar | MoE with few active params (Qwen3-30B-A3B, gpt-oss-20b) |

Benchmarks to read skeptically: MMLU(-Pro), GPQA, MATH, AIME, HumanEval, LiveCodeBench, SWE-bench, Arena Elo. Contamination and prompt-format sensitivity are real.
