# Change log

## 2026-12-16: engine, eval and baselines (CPU only, nothing run on the GPU)

- New: `tinyinfer/engine.py`, `tinyinfer/ops.py` (op registry, moved out of `qwen3_custom.py`), `layers/mlp.py`.
- `qwen3_custom.py` is now only the model. Its CLI moved to `tests/check_custom.py` and `bench/profile_custom.py`,
  so the `python -m tinyinfer.models.qwen3_custom` commands below no longer apply.
- New: `bench/accuracy_eval.py`, `e2e_bench.py`, `run_hf.py`, `run_vllm.py`, `tests/test_engine.py`.
- `forward(last_only=True)` skips the LM head for all but the last position.
- The config loader also accepts `rope_theta` nested in `rope_parameters` (transformers 5).
- On the GPU, run first: `python tests/check_custom.py models/Qwen3-1.7B`, then `bench/accuracy_eval.py`.

# Previous session, 2026-12-15

Status key: **verified** = ran on the RTX 2080 Ti and matched the reference; **compile-checked** = builds for
sm_75 with no spills, not yet run on the GPU (this machine has no GPU); **reverted** = tried, measured, undone.

| File | Change | Status |
|---|---|---|
| `csrc/GEMM.cu` | `TC_BK` 32 -> 16 to fit 2 blocks/SM; `gemm_tc` K-tile loaders generalized (`TC_TPR`, `TC_PASSES`) | **reverted** to 32: `gemm_tc` +4.8% slower (248 -> 260 us), forward 0.94x -> 0.90x. The loader generalization stays and is harmless at BK=32 |
| `csrc/GEMM.cu` | new `gemm_tc2` (ldmatrix + `mma.sync.m16n8k8`, direct C-fragment epilogue); `gemm(x, w, variant=0)` selects it with `variant=1`. Default unchanged | **verified correct, performance mixed** (+17% at 2048x2048x6144, -6% to flat elsewhere); kept as opt-in |
| `csrc/attention.cu` | new op: decode (split-K, S=1) and prefill (two-pass WMMA, S>1) kernels, one entry `attention(q, k, v, mode=0)` | **verified** (26 cases, full model, 1.07x forward) |
| `csrc/attention.cu` | decode v2 (`mode=1`), prefill v2 single-pass `mma.sync` (`mode=3`), decode v1 (`mode=4`) kept for A/B; `DEC_MIN_CHUNK` 64 -> 32 (affects v1's split count too) | **verified**: decode v2 1.3-1.5x, prefill v2 1.7-2.0x faster than v1 |
| `csrc/attention.cu` | auto dispatch (`mode=0`) switched to decode v2 and prefill v2 (decode v1 if H/KVH is not 1, 2, 4, 8) | **verified** in the full model (profile shows `attn_prefill_fa`) |
| `python/tinyinfer/models/qwen3_custom.py` | `--gemm-variant {0,1}` to run the full model with the ldmatrix GEMM | **verified**, no benefit (below) |
| `python/tinyinfer/models/qwen3_custom.py` | `attention_ref` + `"attention"` in `TORCH_OPS`/`OP_SOURCES`; `Qwen3Custom._attention` override | **verified** |
| `python/tinyinfer/models/qwen3_custom.py` | prints `prompt:` and `custom output:`; `explain_divergence` (teacher-forced logit gap at the first flip), `--tie-margin`; PASS if a generation flip is a near tie | **verified** (reported "near tie", gap 1.6e-2) |
| `python/tinyinfer/models/qwen3_custom.py` | `--bench-decode N`: times N decode steps, prints ms/token, tok/s, effective GB/s and the bandwidth ceiling; NVTX/profiler-wrapped for nsys | **verified** |
| `tests/test_hf_parity.py` | new: logits/hidden-state parity vs HF fp16, fp16 range check | **verified** (relL2 2-3e-3, peak 19% of fp16 max) |
| `tests/test_attention.py` | new: all attention variants, peaky-softmax case, A/B benchmarks | **verified** (all 4 variants pass) |
| `tests/test_gemm.py` | checks and times both GEMM variants next to cuBLAS | **verified** |
| `docs/gemm_tuning.md`, `docs/attention.md`, `docs/changelog.md` | measurements, findings, how to revert | - |
| `README.md` | Status rows for M0 and M1 only (milestone list stays M0-M4) | - |

Not touched: `TARGET_README.md`, `qwen3_ref.py`, the other `csrc/*.cu` files and their tests.

## Full-model results so far (seq_len 512, `--profile`)

| State | custom forward | vs reference (about 64.0 ms) |
|---|---|---|
| custom ops except attention, GEMM BK=32 | 68.48 ms | 0.94x |
| same, GEMM BK=16 | 70.98 ms | 0.90x |
| + attention v1 (GEMM BK=16 still on the GPU) | 59.70 ms | 1.07x |
| + attention v1, GEMM back to BK=32 | **54.90 ms** | **1.17x** |
| + attention v2 defaults (decode v2, `attn_prefill_fa`) | **53.91 ms** | **1.19x** |
| same with `--gemm-variant 1` | 54.63 ms | 1.17x |

## Decode result (batch 1, all custom kernels, `--bench-decode 128`)

128 tokens in 1232 ms = **9.63 ms/token, 103.9 tok/s**. Weights read per token 3.44 GB, so 357 GB/s effective =
58% of 616 GB/s; the bandwidth ceiling is 5.59 ms/token, 179 tok/s. The GEMV kernels alone run at 543-583 GB/s
in `test_gemv.py` (about 6.1 ms/token at 560 GB/s), so roughly 3.5 ms/token is outside the weight matmuls: many small
kernels per layer and host-side launch/sync overhead (about 400 launches and one host sync per token). Not yet
confirmed with `nsys`.

### Decode profile (nsys, 128 decode tokens, `--bench-decode 128`)

Per token: `gemv_kernel` 6.26 ms over 197 launches (about 550 GB/s on 3.44 GB, roughly 89% of the 616 GB/s peak);
all GPU kernels about 7.6 ms; wall 9.63 ms without the profiler (14.39 ms under nsys, whose per-launch tracing cost
shows the loop is CPU launch-bound). About 820 kernel launches per token, of which about 250 are nine PyTorch
elementwise kernels (`arange`, `cos`, `sin`, `neg`, `fill`, copies) that rebuilt the RoPE cos/sin table in every one
of the 28 layers (about 0.36 ms of GPU time). Decode attention is 0.14 ms per token (partial 3.4 us + combine 1.6 us
per layer) and negligible. The 5-token prompt prefill is inside the timed region (24 ms of 1842 ms) and its
`gemm_tc` calls take about 87 us for 2048x2048 at M=5 (16 blocks, about 96 GB/s).

Change: `Qwen3Custom` now builds the RoPE cos/sin once per forward (`self._rope`) instead of once per layer
(about 250 fewer launches per token). **Measured: 9.56 -> 7.71 ms/token, 104.6 -> 129.7 tok/s (two runs, both
7.71), 446 GB/s effective, 72% of the ceiling.** `cos_kernel_cuda` instances dropped from 3612 to 129. From the
kernel table (gemv_kernel = 86.3% = 801 ms over 128 tokens) all GPU kernels sum to about 7.25 ms/token, so only about
0.5 ms/token (6%) of wall time is the GPU waiting; CUDA graphs would gain at most that. The rest of the gap to the
5.59 ms floor is kernel time: GEMV at about 550 GB/s (6.26 ms), rmsnorm about 0.37 ms, about 300 tiny kernels, and
the prompt prefill inside the timed region (about 0.19 ms/token). Next candidates: fuse residual add into rmsnorm
(56 PyTorch adds per token), CUDA graphs for the whole decode step, a small-M GEMM path for short prompts.

## To run on the GPU box next

```bash
cd ~/llm_kernel_inference/python
python ../tests/test_attention.py      # still passes with the new auto dispatch (mode 0 cases)
python -m tinyinfer.models.qwen3_custom ../models/Qwen3-1.7B --max-new-tokens 32 --profile --seq-len 512 --iters 20
python -m tinyinfer.models.qwen3_custom ../models/Qwen3-1.7B --max-new-tokens 32 --profile --seq-len 512 --iters 20 --gemm-variant 1
```
The last two compare the full forward with the WMMA GEMM and the ldmatrix GEMM. Also sync `csrc/GEMM.cu`: the BK=32
file is what the GPU should be running (the earlier profile at 259.6 us/call was still the BK=16 build).

## Pending (to pick up later)

State at the end of this session: full forward 1.19x the PyTorch reference at seq 512; batch-1 decode
7.71 ms/token (129.7 tok/s, 72% of the 179 tok/s ceiling); all custom kernels verified.

1. **Per-kernel decode table** (needs the existing `decode.sqlite`, or re-run the nsys command in
   "Decode profile"): ms/token, launches/token and average us for each kernel. Expectation: GPU is about 94% busy,
   so the wins are in kernel time, not launches.
2. **Fuse the small kernels** (about 300 tiny launches per token, maybe 0.4-0.6 ms): residual add into rmsnorm
   (56 PyTorch `add` per token), the remaining per-layer PyTorch glue (`arange`, `copy`, `fill`), decode rmsnorm
   (about 114 calls/token).
3. **GEMV**: 6.26 ms/token at about 550 GB/s against a 5.6 ms floor; at most about 0.5 ms to gain.
4. **CUDA graphs** for the decode step: at most about 0.5 ms/token now (GPU idle about 6%); needs position and
   context length read from device memory. Part of M2.
5. **M2 engine items**: EOS stopping, tok/s reporting, time prefill separately from decode (the prompt prefill
   is about 0.19 ms/token of the timed region).
6. **Large-M GEMM** (0.65-0.71x of cuBLAS at M >= 2048): 3-stage pipeline or larger tile. Only matters for long prompts.
7. **Small-M GEMM** (M = 2..16, e.g. a 5-token prompt: about 87 us for 2048x2048, about 96 GB/s): affects first-token latency.
8. Housekeeping: the stray `models/qwen3_custom.py` and `models/qwen3_ref.py` on the GPU box are unused copies;
   `tests/golden.py` exists on the GPU box but not in the local repo; the changes in this log are uncommitted.

