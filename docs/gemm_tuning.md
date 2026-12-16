# GEMM tuning log (RTX 2080 Ti, sm_75)

Kernel: `csrc/GEMM.cu`, `gemm_tc` (WMMA 16x16x16, fp16 in, fp32 accumulate, `Y = X @ W^T`).
Benchmark: `python ../tests/test_gemm.py` (run from `python/`), compared against cuBLAS (`x @ w.T`).

## Current numbers (measured, TC_BK = 32, the version before the change below)

Standalone GEMM (`tests/test_gemm.py`):

| Shape (M x K x N) | custom | cuBLAS | custom / cuBLAS |
|---|---|---|---|
| 512 x 2048 x 6144 | 0.421 ms, 30.6 TFLOPS | 0.382 ms, 33.7 TFLOPS | 0.91x |
| 2048 x 2048 x 6144 | 1.654 ms, 31.2 TFLOPS | 1.134 ms, 45.5 TFLOPS | 0.69x |
| 4096 x 4096 x 4096 | 3.654 ms, 37.6 TFLOPS | 2.446 ms, 56.2 TFLOPS | 0.67x |

Decode GEMV (`tests/test_gemv.py`), weight bytes read per second (2080 Ti peak is about 616 GB/s):

| Shape (N x K) | custom | torch |
|---|---|---|
| 6144 x 2048 | 46.3 us, 543 GB/s | 48.5 us, 519 GB/s |
| 151936 x 2048 (LM head) | 1067 us, 583 GB/s | 1069 us, 582 GB/s |

Full forward, Qwen3-1.7B, seq_len 512 (`--profile`): reference 64.08 ms, custom 68.48 ms, **0.94x**.
`gemm_tc` is 48.9 ms of the 67.1 ms CUDA time (72.9%, 197 calls, 248 us average). The rest is mostly
PyTorch attention (fp32 `volta_sgemm_64x64_tn`, `softmax_warp_forward`, elementwise ops, a DtoD memcpy).

Correctness: 28/28 layers `ok`, logits max|diff| 2.3e-2, argmax identical, 64-token greedy generation identical.

## What was tried

### 1. Fix occupancy: TC_BK 32 -> 16  (measured: slower, reverted to 32)

Finding (from `nvcc -arch=sm_75 -Xptxas -v`, before the change):

```
gemm_tc: 124 registers, 40960 bytes smem, 0 spills
```

The kernel declares `__launch_bounds__(256, 2)`, which asks for 2 blocks per SM, but Turing has only
64 KB of shared memory per SM. Two blocks need 2 x 40 KB = 80 KB, so only **1 block (8 warps) can be
resident per SM**. Too few warps to hide global-load and MMA latency, which fits the gap to cuBLAS
growing with matrix size.

Change: the K-tile `TC_BK` is now a constant, set to 16. Smem row stride becomes 24 halves (48 B), which
is still bank-conflict-free for 8-row fragment loads. Each thread now moves 1 uint4 of A and 1 of B per
tile instead of 2 (`TC_PASSES`).

```
TC_BK = 32: 128 regs, 40960 B smem -> 1 block/SM
TC_BK = 16: 126 regs, 24576 B smem -> 2 blocks/SM (51 KB of 64 KB, 126*256*2 regs <= 64K), 0 spills
```

Trade-off: one `__syncthreads` per 16 K instead of per 32 K, so more barrier overhead per MMA.

Result (full forward, seq_len 512, `--profile`, same machine, same session):

| | TC_BK=32 (1 block/SM) | TC_BK=16 (2 blocks/SM) |
|---|---|---|
| `gemm_tc` average | 248.1 us | 260.1 us (+4.8%) |
| `gemm_tc` total (197 calls) | 48.88 ms | 51.25 ms |
| forward, custom vs ref | 68.48 ms vs 64.08 ms (0.94x) | 70.98 ms vs 63.95 ms (0.90x) |

Other kernels moved by under 1% between the two runs (e.g. `rmsnorm_kernel` 14.99 -> 14.94 us), so the
`gemm_tc` change is real. Correctness was unaffected (all 28 layers ok, generation identical).

Conclusion: doubling resident warps did not help; the extra barriers and halved per-tile work outweighed it.
The kernel is probably limited by its inner loop (fragment loads and MMA issue), not by latency hiding.
`TC_BK` is back to 32 (the measured baseline). The standalone `test_gemm.py` numbers for BK=16 were not
collected; the table above is from the full-model profile.

### 2. ldmatrix + mma.sync instead of WMMA  (implemented as `variant=1`, compile-checked, NOT yet measured)

Hypothesis after attempt 1 failed: the inner loop (fragment loads and MMA issue) is the limit, so take control of
it. `gemm_tc2` keeps the same 128x128x32 tile, loaders and register-staged double buffering, but reads fragments
with `ldmatrix.x4` and feeds `mma.sync.m16n8k8` directly, and writes the C fragments straight to global memory.

Evidence from the compiled SASS (`cuobjdump -sass`, per K-tile of 32, i.e. two k16 steps), before measuring:

| | `gemm_tc` (WMMA) | `gemm_tc2` |
|---|---|---|
| HMMA | 64 | 64 |
| LDSM (ldmatrix) | 24 | 12 |
| LDS (scalar smem loads) | 16 | 0 |
| STS | 40 | 8 |
| registers / smem | 128 / 40 KB | 143 / 40 KB |

So the premise that WMMA issues many scalar loads was wrong: it already compiles to ldmatrix. v2 removes half the
LDSM, the scalar LDS and the shared-memory epilogue round trip, but the 64 HMMAs per tile are identical. Expect a
small gain at best. If the gain is small, the limit is elsewhere: one block (8 warps) per SM because 40 KB smem x 2
does not fit in 64 KB, one barrier per 32 K, and only 2 pipeline stages (cuBLAS's kernel name says `stages_3`).

Selected per call: `gemm(x, w, variant)`; the model uses the default (0) until v1 is shown faster.
To measure: `python ../tests/test_gemm.py` prints WMMA v0, mma v1 and cuBLAS side by side.

Full-model confirmation of the BK=16 revert (seq_len 512, attention still v1 in this run): with `TC_BK = 32` back on
the GPU, `gemm_tc` averages 233.7 us (46.04 ms total, 87.5% of CUDA time) against 259.5 us with BK=16, and the
forward is 54.90 ms vs 64.00 ms for the reference, **1.17x** (was 1.07x with BK=16). The first BK=32 profile read
248 us, so run-to-run spread on this card is about 6%.

Result (`tests/test_gemm.py`, both variants correct on all 6 shapes). TFLOPS, WMMA v0 / mma v1 / cuBLAS:

| Shape (M x K x N) | WMMA v0 | mma v1 | cuBLAS | v1 / v0 | v1 / cuBLAS |
|---|---|---|---|---|---|
| 512 x 2048 x 6144 | 30.8 | 29.0 | 31.7 | 0.94x | 0.91x |
| 2048 x 2048 x 6144 | 31.0 | 36.2 | 55.5 | 1.17x | 0.65x |
| 4096 x 4096 x 4096 | 40.9 | 40.1 | 56.2 | 0.98x | 0.71x |

Verdict: not a clear win. It helps at 2048x2048x6144 (+17%) and is flat or slightly slower elsewhere; run-to-run
noise is about 5% (cuBLAS 512x2048x6144 read 33.7 in the first run and 31.7 here, and v0 at 4096^3 read 37.6 and
40.9). Default stays variant 0. As the SASS counts predicted, instruction savings alone do not close the gap.
At the prefill shape of the model (M = 512 tokens) the custom GEMM is already within 3-9% of cuBLAS, so most of the
remaining gap shows up only for large M. Full model (seq_len 512, attention v2 in both runs): `gemm_tc2` averages 236.4 us per call (46.57 ms total) against
235.6 us (46.41 ms) for `gemm_tc`, and the forward is 54.63 ms vs 53.91 ms. No difference beyond noise, so variant 0
stays the default and v1 is kept only as an opt-in (`--gemm-variant 1`). GEMM is now 89.4% of CUDA time.

Next candidates, by expected value: a 3-stage pipeline (needs more than 48 KB dynamic smem, so 1 block/SM stays),
a tile shape that avoids wave quantization at M = 512 (128 x 128 gives 4 x 48 = 192 blocks on 68 SMs = 2.8 waves),
and 256-thread blocks with a 128 x 256 tile for large M.

## Ideas not yet tried

- `__launch_bounds__(256, 1)` with BK=32 to stop the compiler targeting 2 blocks that cannot fit.
- A 128x64 tile for small M (prefill with short prompts under-fills the 68 SMs).
- Fused attention (decode, then flash-style prefill) to remove the PyTorch attention kernels (about 15% of CUDA time).
