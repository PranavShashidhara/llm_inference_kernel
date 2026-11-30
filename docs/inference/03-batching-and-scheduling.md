# 03. Batching and scheduling

Batching is the main throughput lever (decode AI $\approx B$, see 01). The hard part is that requests arrive at random times, with different prompt lengths and unknown output lengths.

## 1. Static (request-level) batching

Group $B$ requests, run them together until **all** finish.
- Short outputs wait for the longest one (idle "bubbles" with padding).
- New requests wait for the whole batch to finish, giving poor latency and utilisation.
- Fine for offline fixed-size jobs. Bad for serving.

## 2. Continuous batching (iteration-level scheduling)

Introduced by **Orca**, and used by vLLM, TGI, TensorRT-LLM (in-flight batching), SGLang.

At *every decode iteration* the scheduler:
1. removes finished sequences (freeing their KV),
2. admits waiting requests whenever there is KV memory and token budget,
3. runs one forward over the *current* set.

```
iter:   1  2  3  4  5  6  7
seq A:  P  D  D  D  D  ✓
seq B:  P  D  D  D  D  D  D  ✓
seq C:        P  D  D  D  D  D   ← C joined at iter 3, taking A's freed slot
```

Result: near-100% slot utilisation and big throughput gains (the Orca/vLLM papers report several-fold to over 20×, depending on baseline).

**Implementation consequence:** the batch contains sequences at *different positions* with *different lengths*, so kernels must support **ragged / variable-length** inputs (packed tokens plus `cu_seqlens` or block tables), not rectangular `[B, T]` tensors. Prefill tokens and decode tokens can sit in the *same* forward pass (a "mixed batch").

## 3. Token budget

Schedulers cap each step by `max_num_batched_tokens` (and `max_num_seqs`). A prefill of 8000 tokens consumes 8000 budget units. A decode consumes 1. This is the knob trading TTFT against decode latency.

## 4. Chunked prefill (Sarathi-Serve)

Problem: a big prompt's prefill blocks all decodes for a long step, causing a TPOT spike for everyone.

Fix: **split prompts into chunks** (for example 512 to 2048 tokens) and schedule each chunk together with ongoing decodes ("stall-free batching"). Each iteration then has bounded work.

- Benefit: smooth TPOT, and better compute use because decodes (memory-bound) and prefill chunks (compute-bound) **overlap their resource needs**.
- Cost: slightly more total prefill overhead (re-reading KV of earlier chunks), and larger TTFT for the chunked request.
- Attention for a chunk attends to its own tokens plus the cached earlier chunks, which is the same $S\ne T$ mask logic as in the reference.

## 5. Scheduling policies

- **FCFS** (default). Simple and fair, but suffers head-of-line blocking from long requests.
- **Priority / SLO-aware** (shortest remaining, deadline-based, multi-tenant fair share).
- **Prefix-aware** (SGLang): order requests to maximise radix-cache hits.
- **Length prediction:** estimating output length improves packing (research and some production).

## 6. Memory pressure: preemption

If KV memory runs out mid-flight (outputs are unpredictable), the scheduler must free space:
- **Recompute:** drop the victim's KV and re-prefill it later (cheap if a prefix cache hits).
- **Swap:** copy KV blocks to CPU RAM and bring them back later.
- Victims are chosen by policy (typically the latest-arrived, LIFO).

Over-admission is the root cause, so the scheduler reserves headroom or uses watermarks.

## 7. Prefill-decode disaggregation

Run prefill and decode on **different GPU pools**, and transfer the KV cache between them.

- Why: the phases want different configurations (prefill: compute-optimised, high TP for low TTFT. Decode: bandwidth-optimised, large batches) and they interfere when co-located.
- Systems: DistServe, Splitwise, Mooncake (Kimi), NVIDIA Dynamo, llm-d, vLLM and SGLang disaggregated modes.
- Cost: KV transfer over NVLink, InfiniBand or RDMA. It needs a fast interconnect and pays off at scale and with strict SLOs.
- Rule of thumb: chunked prefill is the simple option. Disaggregation helps when you must hit tight TTFT *and* TPOT jointly at high load.

## 8. Other scheduling ideas

- **Multi-step scheduling:** run several decode iterations per scheduler invocation to cut CPU overhead.
- **Async scheduling / overlap:** prepare step $n+1$ on CPU while the GPU runs step $n$.
- **Request routing across replicas:** cache-aware (send to the replica with the longest matching prefix), load-aware.
- **Admission control and load shedding** protect SLOs under overload.

## 9. What a scheduler tracks

```
waiting queue ──admit──▶ running set ──finish──▶ done
      ▲                      │ preempt
      └──────────────────────┘
state per request: prompt tokens, generated tokens, block table, sampling params, status
resources: free KV blocks, token budget, seq budget
```

## 10. Why this matters for kernel design

- Kernels must accept **mixed prefill and decode** and **ragged lengths** in one launch.
- Shapes change every iteration, which collides with CUDA graphs (see 10), so engines capture graphs for a set of *bucketed* batch sizes and pad up.
- The decode step is short (about milliseconds), so **CPU scheduling overhead** and launch gaps are visible and are optimised away aggressively.
