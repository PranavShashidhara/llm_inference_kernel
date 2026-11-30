# 11. Serving systems and metrics

## 1. Metrics that matter

```
request arrives ──[queue]──▶ prefill ──▶ 1st token ──▶ tok ──▶ tok ──▶ ... ──▶ last token
                 |<--------- TTFT --------->|<-ITL->|<-ITL->|
                 |<------------------- end-to-end latency ------------------->|
```

| Metric | Definition | Driven by |
|---|---|---|
| **TTFT** | time to first token (queueing + prefill) | prompt length, prefill speed, queueing, prefix cache hits |
| **TPOT / ITL** | time per output token / inter-token latency | decode step time, batch size, interference from prefill |
| **E2E latency** | TTFT $+$ (output tokens $-1$) $\times$ TPOT | both |
| **Throughput** | total tokens/s (input, output or both) | batch size, kernel efficiency, memory |
| **Request throughput** | requests/s | tokens per request |
| **Goodput** | requests/s that **meet the SLO** (for example TTFT < 500 ms and TPOT < 50 ms) | the metric that matters in production |
| **Cost** | $/million tokens = GPU-$/hr / (tokens/hr) | utilisation |
| **p50 / p95 / p99** | percentile latencies | tail behaviour (preemption, spikes) |

Human reading speed is about 5 to 10 tok/s, so TPOT of about 30 to 50 ms feels "instant" for chat. Agents and reasoning workloads care more about total throughput and E2E.

**Tension:** throughput rises with batch size while latency worsens. The operating point is where you meet SLOs at the highest load.

## 2. Open-source and commercial engines

| Engine | Strengths | Notes |
|---|---|---|
| **vLLM** | PagedAttention, continuous batching, huge model support, broad hardware, large community | de-facto standard. V1 engine redesign with async scheduling, chunked prefill and prefix caching on by default |
| **SGLang** | RadixAttention, fast scheduler, structured outputs and a programming frontend, strong for agents and DeepSeek-style MoE and EP | very competitive throughput |
| **TensorRT-LLM** | NVIDIA-optimised kernels, FP8/FP4, in-flight batching, graph compile | best peak on NVIDIA, but more build complexity. **Dynamo** orchestrates disaggregated serving. |
| **llama.cpp / Ollama** | GGUF quantization, CPU+GPU hybrid, Apple Silicon, tiny footprint | best for local and edge |
| **TGI** (Hugging Face) | production-ready, Rust router | slower-moving now |
| **LMDeploy (TurboMind)** | strong quantized performance | |
| **MLC-LLM / WebLLM** | compile to many backends including browser | |
| **MLX / mlx-lm** | Apple Silicon | |
| **ExLlamaV2/V3, Aphrodite, Text-gen-webui** | consumer GPU quant focus | |
| **llm-d, KServe, Ray Serve, Triton Inference Server** | orchestration and Kubernetes layers over engines | |

Engines differ mostly in: scheduler quality, kernel library, quantization support, speculative decoding support, multi-GPU strategy, and hybrid or MoE model coverage.

## 3. Anatomy of a serving stack

```
client ──HTTP/gRPC (OpenAI-compatible API, SSE streaming)──▶
  API server (tokenise, chat template, tool-call parsing, detokenise)
     ──▶ scheduler (queues, KV block manager, batching)
         ──▶ model runner (builds batch tensors, launches CUDA graph / kernels)
             ──▶ GPU workers (TP/PP/EP ranks, NCCL)
         ◀── sampler (logits → tokens)
  ◀── streaming back (incremental detokenisation, stop-string handling)
```

- **CPU-side work** (tokenisation, detokenisation, scheduling, JSON parsing) can bottleneck fast GPUs, so engines use separate processes, async queues and multi-step scheduling.
- **Streaming:** Server-Sent Events send tokens as produced. Incremental detokenisation must handle multi-byte characters split across tokens.
- **OpenAI-compatible endpoints** (`/v1/chat/completions`, `/v1/completions`, embeddings) are the lingua franca.

## 4. Benchmarking properly

1. **Define the workload:** input/output length distribution (ShareGPT-like, fixed lengths, long-context RAG, agent traces), arrival process (Poisson at rate $\lambda$ req/s, or closed loop with $C$ clients), and prefix-sharing pattern. Results are meaningless without these.
2. **Sweep load:** plot **latency vs throughput** (the "knee" curve). Report goodput at SLO.
3. **Warm up**, run long enough for steady state, and pin clocks and report GPU, driver and library versions.
4. **Measure** TTFT, TPOT, E2E at p50/p95/p99, plus token throughput (input and output separately).
5. **Compare equal-quality settings:** same precision, same sampling, same max-batch, verifying outputs are sane (a faster engine that emits garbage isn't faster).
6. **Tools:** `vllm bench serve` (benchmark_serving), `genai-perf`, `guidellm`, `lm-eval` for quality, `sglang.bench_serving`, `llmperf`. MLPerf Inference is the standard cross-vendor benchmark.
7. **Beware:** fixed output length (`ignore_eos`) vs natural stopping, prefix-cache hits inflating numbers, tiny batch sizes hiding scheduler issues, and client-side bottlenecks.

## 5. Capacity planning (back-of-envelope)

Given an average request with $P$ input and $O$ output tokens, target rate $R$ req/s:

1. **KV memory per request** $=(P+O)\times \text{KV bytes/token}$ and **concurrency** $=$ usable KV memory / that. By Little's law: concurrency $\approx R\times\text{E2E latency}$.
2. **Decode throughput needed** $=R\cdot O$ tok/s. Compare to the batch decode throughput of the GPU (from roofline, 12).
3. **Prefill throughput needed** $=R\cdot P$ tok/s. Compare to prefill capacity ($\approx$ 0.5 × peak FLOP / $2N_{params}$).
4. Add headroom (30 to 50%) for burstiness. Choose TP/DP layout (09).

## 6. Reliability and operations

- **Autoscaling** on queue depth or KV utilisation. Cold start is slow (loading tens of GB). Use pre-pulled weights, fast storage and weight streaming.
- **Cache-aware routing**, **sticky sessions** for multi-turn.
- **Observability:** Prometheus metrics (queue length, running and waiting seqs, KV usage %, preemptions, TTFT, TPOT histograms), tracing, GPU health (ECC, thermal throttling, XID errors).
- **Multi-LoRA serving**, **multi-model** multiplexing, **quota and rate limiting**, **priority tiers**, **safety filters**.
- **Failure handling:** a rank crash in TP kills the group, so restart policies and request retries matter.
- **Determinism and versioning:** pin model, engine, kernel and sampling versions. Silent numerical changes can alter outputs.

## 7. Edge and local inference

- **Memory-bandwidth-bound** on laptops and phones (about 50 to 400 GB/s), so tokens/s $\approx$ bandwidth / model bytes. A 4-bit 8B model (about 4.5 GB) on a 100 GB/s device gives about 20 tok/s ceiling.
- **Quantization is mandatory** (GGUF Q4_K_M, MLX 4-bit).
- **Unified memory** (Apple) avoids PCIe copies, so the whole RAM is usable by the GPU.
- **CPU inference:** AVX2/AVX-512/AMX, NEON, with quantized dot-product kernels.
- **NPU and mobile runtimes:** ExecuTorch, MLC, Core ML, ONNX Runtime, QNN.
- **Small models** (0.5B to 4B, distilled) with speculative decoding help.

## 8. Cost levers, ranked (typical)

1. Right-size the model and use distillation or a smaller model when quality allows.
2. Quantize (FP8 or INT4 weights, FP8 KV).
3. Raise utilisation: continuous batching, higher concurrency, prefix caching.
4. Use MoE (low active params) where memory allows.
5. Speculative decoding for latency-sensitive tiers.
6. Disaggregation and cache-aware routing at scale.
7. Better kernels and CUDA graphs (often 10 to 30%).
8. Cheaper or newer hardware with a better $/token, and spot capacity for batch work.
