# 09. Glossary (models and methods)

| Term | Meaning |
|---|---|
| **Autoregressive** | generates one token at a time, each conditioned on the previous ones |
| **Base model** | pretrained only, no instruction tuning |
| **BF16 / FP16 / FP8** | 16-bit and 8-bit floating-point formats (see inference/06) |
| **BPE** | byte-pair encoding tokenizer |
| **Causal mask** | stops a position attending to later positions |
| **Chain of thought (CoT)** | intermediate reasoning text before the answer |
| **Chinchilla** | scaling-law result: about 20 training tokens per parameter is compute-optimal |
| **Context window** | maximum tokens (prompt and output) the model handles |
| **DeltaNet** | linear attention that corrects its memory toward the new value instead of just adding |
| **Distillation** | training a small model to imitate a larger one |
| **DPO** | preference optimisation without a reward model or RL loop |
| **Embedding** | vector for a token id (rows of $E$) |
| **Expert** | one FFN inside an MoE layer |
| **FFN / MLP** | per-token feed-forward sublayer |
| **GELU / SiLU** | smooth activation functions |
| **GQA** | grouped-query attention: share each KV head among a group of Q heads |
| **GRPO** | RL algorithm that normalises rewards within a sampled group; no value net |
| **Head dim ($d_h$)** | per-head vector size |
| **Hybrid model** | mixes attention layers with recurrent or SSM layers |
| **In-context learning** | learning a task from prompt examples, no weight update |
| **Instruct model** | base plus SFT and preference tuning |
| **KV cache** | stored keys and values of past tokens |
| **LayerNorm / RMSNorm** | normalisation layers (RMSNorm omits mean-centering) |
| **LM head** | final matrix mapping hidden state to vocab logits |
| **LoRA** | low-rank adapter fine-tuning |
| **Logits** | unnormalised scores over the vocabulary |
| **Mamba** | selective state-space model |
| **MHA / MQA** | multi-head / multi-query attention |
| **MLA** | multi-head latent attention: low-rank compressed KV (DeepSeek) |
| **MoE** | mixture of experts: sparsely activated FFNs |
| **MTP** | multi-token prediction |
| **NoPE** | no positional encoding |
| **PPO** | policy-gradient RL algorithm used in RLHF |
| **Pre-norm** | norm applied before each sublayer, inside the residual branch |
| **QK-norm** | RMSNorm on queries and keys |
| **QLoRA** | LoRA on a 4-bit quantized base |
| **Residual stream** | the running activation $x$ that each block adds to |
| **Reward model** | model scoring responses by preference |
| **RLHF / RLAIF / RLVR** | RL from human feedback / AI feedback / verifiable rewards |
| **RoPE** | rotary position embedding |
| **Router / gate** | module choosing which experts a token goes to |
| **Scaling law** | predictable loss vs compute, params and data relation |
| **SFT** | supervised fine-tuning on demonstrations |
| **Sliding-window attention** | attend only to the last $w$ tokens |
| **SSM** | state-space model |
| **SwiGLU** | gated FFN with SiLU: $(\text{SiLU}(xW_g)\odot xW_u)W_d$ |
| **Tied embeddings** | LM head shares weights with the input embedding |
| **Tokenizer** | maps text to token ids and back |
| **Top-k (MoE)** | number of experts each token uses |
| **Weight absorption** | folding MLA up-projections into neighbouring matmuls |
| **YaRN** | RoPE-scaling method to extend context |
