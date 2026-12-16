# Attention kernels (`csrc/attention.cu`)

One op, `attention(q, k, v, mode=0)`: q `[S, H, 128]`, k and v `[T, KVH, 128]` (the KV cache rows, `T >= S`),
fp16, causal, GQA (Qwen3-1.7B: H=16, KVH=8). Query `s` sits at absolute position `T-S+s`. Dispatch by `S`:
`S == 1` runs the decode kernel, otherwise the prefill kernel. `mode=1/2` forces decode/prefill (for tests).
`Qwen3Custom._attention` calls it; `attention_ref` in `qwen3_custom.py` is the PyTorch fallback and oracle.

**Status: correct on the 2080 Ti.** `tests/test_attention.py` passes all 26 cases (decode T=1..4096 incl. split
boundaries, prefill S=1..512 ragged, cache-offset prefill, auto dispatch); max|diff| vs PyTorch <= 2e-3. In the full
model every layer matches the reference. Greedy generation diverged at generated token 5 (" Italy" vs " the") with
the reference's top-2 logit gap 1.6e-2 and logits max|diff| 2.3e-2 through the decode path: a near tie, not a bug.

## Measured (RTX 2080 Ti, `tests/test_attention.py`, H=16, KVH=8, D=128)

Decode, one query over T cached tokens (KV bytes read per second; GEMV on the same card reaches about 583 GB/s):

| T | custom | torch | custom bandwidth | speedup |
|---|---|---|---|---|
| 512 | 18.8 us | 348.9 us | 111.5 GB/s | 18.6x |
| 2048 | 42.1 us | 323.4 us | 199.1 GB/s | 7.7x |
| 4096 | 65.3 us | 355.3 us | 256.8 GB/s | 5.4x |

Prefill, S = T (useful causal FLOPs):

| S | custom | torch | custom TFLOPS | speedup |
|---|---|---|---|---|
| 128 | 0.026 ms | 0.317 ms | 2.5 | 12x |
| 512 | 0.120 ms | 0.541 ms | 8.9 | 4.5x |
| 2048 | 1.223 ms | 7.556 ms | 14.0 | 6.2x |

Full forward, Qwen3-1.7B, seq_len 512: ref 63.97 ms, custom 59.72 ms, **1.07x** (was 0.90-0.94x before
attention). `attn_prefill` is 2.32 ms of 57.7 ms CUDA time (4.0%, 83 us per layer); the PyTorch attention
kernels (fp32 sgemm, softmax, copies, elementwise) are gone from the profile. `gemm_tc` is now 88.5%.

Gaps: decode reaches only 44% of achievable bandwidth at T=4096 and is latency-bound at short T (two launches,
few blocks); prefill is at 14 TFLOPS against the GEMM's 30-37.

## Decode (S == 1): split-K flash-decoding

Batch-1 decode attention is memory-bound: it streams K and V once. 16 query heads alone would fill
16 blocks on 68 SMs, so the cache is split along T.

- Grid `(KVH, nsplit)`, `nsplit = clamp(ceil(T/64), 1, 64)`. Each block reads one chunk of one KV head and serves
  the `G = H/KVH` query heads that share it, so K/V are read once per KV head, not once per query head.
- 4 warps per block; a warp takes one token at a time, each lane owns 4 of the 128 dims (8-byte loads), a warp
  shuffle sums the dot product. Online softmax state per query head: max, sum, 4-dim accumulator per lane.
  Scores are kept in the log2 domain (scale and log2e folded into q) so softmax is `exp2f`.
- The 4 warps are merged through shared memory, per-split `(m, l, acc)` go to a small fp32 workspace, and
  `attn_decode_combine` merges the splits: `out = sum(acc_s * 2^(m_s-M)) / sum(l_s * 2^(m_s-M))`.
- Resources: 109 registers, 16.6 KB smem.
- Target: KV bytes per second near the ~616 GB/s ceiling (the GEMV reaches about 583 GB/s).

## Prefill (S > 1): tiled WMMA, two passes

- Block = 64 queries x one head, 4 warps (16 query rows each), key tiles of 32. Q is staged once through smem
  into registers (8 `matrix_a` fragments); K and V tiles are 128-bit loads, padded to 136 halves per row.
- **Pass 1** computes `S = Q K^T` per tile only to find each row's masked max. **Pass 2** recomputes `S`, forms
  `P = exp2(S*scale - max)` (always <= 1), accumulates the row sum `l` in fp32, rounds P to fp16, and does
  `O += P V` in 8 persistent fp32 accumulator fragments. The epilogue divides by `l`.
- Why two passes: one-pass online softmax must rescale the accumulator by `exp(m_old - m_new)` per row, and
  WMMA does not specify which accumulator element belongs to which row/column. The two-pass form needs no
  rescale and no knowledge of the layout. The price is one extra `QK^T` (about 1.5x the matmul work).
- Causal skipping: a block only visits key tiles up to its last valid query's position.
- Resources: 206 registers, 31.7 KB smem, so at most 2 blocks/SM.
- Padding: query rows past `S` and key rows past `T` are zero-filled; masked scores contribute `P = 0`.

## Numerics

fp32 scores and softmax, fp32 accumulation, fp16 P and fp16 output. The reference also rounds probabilities
to fp16 before `P V`, but normalizes before rounding; here normalization happens after the matmul. Expect
differences around fp16 rounding, not systematic error. `test_attention.py` asserts max|diff| < 2e-2 against the
PyTorch version on randn inputs (outputs are O(1)).

## v2 variants: verified and now the default (`mode=0`)

Selected with the `mode` argument so they can be A/B timed. Both v2 kernels passed every case in
`tests/test_attention.py` (same cases as v1, plus a peaky-softmax case) and are faster, so `mode=0` (auto, what
the model uses) now runs decode v2 for S == 1 (decode v1 if H/KVH is not 1, 2, 4 or 8) and prefill v2 otherwise.
v1 stays reachable as `mode=4` / `mode=2`.

Measured on the 2080 Ti (`python ../tests/test_attention.py`):

| Decode, T | v1 | v2 | v2 bandwidth | v2 / v1 |
|---|---|---|---|---|
| 128 | 14.0 us | 9.8 us | 53.6 GB/s | 1.43x |
| 512 | 13.8 us | 10.5 us | 199.6 GB/s | 1.31x |
| 2048 | 40.1 us | 29.9 us | 280.2 GB/s | 1.34x |
| 4096 | 65.2 us | 44.6 us | 375.8 GB/s | 1.46x |

| Prefill, S | v1 | v2 | v2 TFLOPS (useful) | v2 / v1 |
|---|---|---|---|---|
| 128 | 0.027 ms | 0.016 ms | 4.1 | 1.7x |
| 512 | 0.121 ms | 0.064 ms | 16.8 | 1.9x |
| 2048 | 1.228 ms | 0.615 ms | 27.9 | 2.0x |

Decode v2 is at 376 GB/s of KV at T=4096 (v1: 257; the GEMV reaches about 583), still latency-bound below T=512.
Prefill v2 at 27.9 TFLOPS is close to the GEMM's range (31-40). Full model (seq_len 512, `--profile`): `attn_prefill_fa` is 42.8-43.6 us per layer (1.20-1.22 ms of 52 ms CUDA time,
2.3%) against 82.6 us (2.31 ms, 4.4%) for v1, and the forward is 53.9 ms against 64.0 ms for the PyTorch reference
(1.19x). With both v2 kernels the 32-token greedy generation matched the reference exactly (no near-tie flip this time;
that is rounding luck, not a change in the near-tie behavior seen with v1). Attention is no longer where prefill time goes.

| mode | kernel | what changed |
|---|---|---|
| 4 | decode v1 | the kernel measured above |
| 1 | decode v2 | 16 lanes per token with 16-byte K/V loads (v1: 8 bytes), 2 tokens per warp step, 2 tokens in flight per half-warp so loads overlap the shuffle reductions, 4-shuffle reductions, min split 32 tokens (more blocks for short caches). Templated on G. 79 registers, 8 KB smem for G=2 |
| 2 | prefill v1 | the two-pass WMMA kernel measured above |
| 3 | prefill v2 | single-pass online softmax with raw `mma.sync.m16n8k8` and `ldmatrix`: no second QK^T, S/P/O never leave registers, 17 KB smem (v1: 31.7 KB), 190 registers |

Prefill v2 relies on the documented m16n8k8 fragment layouts: the S tile's C layout is the A layout of the P V
product, so P stays in registers; K is the B operand through a plain `ldmatrix`, V through `ldmatrix.trans`;
row max/sum are shuffles over the 4 lanes of a row; rescaling O is a register multiply (c0,c1 by row g, c2,c3
by row g+8). If `test_attention.py` fails for prefill v2 only, the layout assumptions are where to look first.

To adopt a variant after it passes and is faster: change the auto dispatch in `attention()` (mode 0), or the
`mode` the model passes. The test also adds a peaky-softmax case (q scaled by 4) that random data misses.

## Ideas not tried yet

- Single-pass online softmax with raw `mma.sync.m16n8k8` fragments (known layout): removes the extra `QK^T`.
- Decode: 16-byte K/V loads with two tokens per warp step for more bytes in flight; skip the combine kernel
  for short T.
- Prefill: 3-stage register-staged pipeline, 128-wide key tiles, skip fully masked tiles per warp.
- Paged KV (M4 in TARGET_README): replace `t * KVH * HD` indexing with a block table.
