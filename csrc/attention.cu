// Attention for Qwen3 (GQA, causal, head_dim 128, fp16) on Turing (sm_75).
//
//   out[s, h, :] = softmax_t( q[s, h, :] . k[t, h/G, :] / sqrt(D) ) @ v[t, h/G, :]   for t <= T-S+s
//
// q: [S, H, D]   k, v: [T, KVH, D] (rows are the KV cache, T >= S)   out: [S, H, D]   G = H / KVH
// Query s sits at absolute position T-S+s (S == T for a plain prefill, S == 1 for decode).
//
// Two kernels behind one entry point, picked by S:
//
//  * attn_decode (S == 1): memory-bound, so it is split along T (flash-decoding). Grid (KVH, nsplit):
//    each block streams one chunk of the KV cache once and serves all G query heads that share that KV
//    head. A warp handles one token at a time (each lane owns 4 of the 128 dims), keeps an online
//    softmax (max, sum, 128-wide accumulator) per query head, the 4 warps are merged through smem, and
//    a small second kernel merges the splits.
//
//  * attn_prefill (S > 1): tiled, tensor cores through WMMA. Block = 64 queries x 1 head, 4 warps,
//    each warp owns 16 query rows; key tiles of 32. TWO PASSES over the keys instead of one-pass
//    online softmax: pass 1 only finds each row's max, pass 2 recomputes QK^T, forms
//    P = exp(S - max) (so P <= 1 and no accumulator ever needs rescaling) and accumulates O += P V.
//    That costs one extra QK^T (1.5x the matmul work) but avoids rescaling WMMA accumulators, whose
//    per-element layout is not specified by the API. Rows are divided by the row sum at the end.
//    A single-pass version needs raw mma.sync fragments; see docs/attention.md.
//
// Scores and softmax are fp32, P is rounded to fp16 for the PV matmul, accumulation is fp32.
//
// Experimental variants, selected with the `mode` argument so they can be benchmarked against the above:
//   mode 1  decode v2   (attn_decode_partial2): 16 lanes per token with 16-byte loads, 2 tokens per
//                       warp, 2 tokens in flight per half-warp, smaller splits for short caches.
//   mode 3  prefill v2  (attn_prefill_fa): single-pass online softmax with raw mma.sync.m16n8k8 and
//                       ldmatrix; S, P and the output accumulator all stay in registers.
//   mode 4  decode v1   (attn_decode_partial): the first decode kernel, kept for A/B timing.
//   mode 2  prefill v1  (attn_prefill, two-pass WMMA).
// mode 0 (auto, what the model uses) is decode v2 for S == 1 (v1 if H/KVH is not 1, 2, 4 or 8) and prefill v2
// otherwise; both v2 kernels were verified on the 2080 Ti and are 1.4-2x faster than v1.
#include <cuda_fp16.h>
#include <mma.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

using namespace nvcuda;
namespace py = pybind11;

constexpr int HD = 128;
constexpr float LOG2E = 1.4426950408889634f;

// ======================================================================================
// Decode
// ======================================================================================
constexpr int DEC_THREADS = 128;     // 4 warps
constexpr int DEC_WARPS = DEC_THREADS / 32;
constexpr int DEC_MAXG = 8;          // max query heads per KV head
constexpr int DEC_MAX_SPLIT = 64;
constexpr int DEC_MIN_CHUNK = 32;    // tokens per split, at least

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

__device__ __forceinline__ void load4(const half* p, float f[4]) {
    uint2 u = *reinterpret_cast<const uint2*>(p);          // 4 halves = 8 B, 8 B aligned
    const half2* h = reinterpret_cast<const half2*>(&u);
    float2 a = __half22float2(h[0]), b = __half22float2(h[1]);
    f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y;
}

// Grid (KVH, nsplit). Writes per-(head, split) softmax state: pm = max, pl = sum, pacc = sum p*v.
// All scores are in the log2 domain (scale * log2e folded into q) so softmax uses exp2f.
__global__ void __launch_bounds__(DEC_THREADS)
attn_decode_partial(const half* __restrict__ q, const half* __restrict__ k, const half* __restrict__ v,
                    float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc,
                    int T, int KVH, int G, int chunk, int nsplit, float scale_log2) {
    __shared__ float sm_m[DEC_WARPS][DEC_MAXG];
    __shared__ float sm_l[DEC_WARPS][DEC_MAXG];
    __shared__ float sm_acc[DEC_WARPS][DEC_MAXG][HD];

    const int kvh = blockIdx.x, split = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t0 = split * chunk, t1 = min(T, t0 + chunk);

    float qf[DEC_MAXG][4], m[DEC_MAXG], l[DEC_MAXG], acc[DEC_MAXG][4];
    #pragma unroll
    for (int g = 0; g < DEC_MAXG; ++g) {
        m[g] = -INFINITY; l[g] = 0.f;
        #pragma unroll
        for (int e = 0; e < 4; ++e) { acc[g][e] = 0.f; qf[g][e] = 0.f; }
        if (g < G) {
            load4(q + (size_t)(kvh * G + g) * HD + lane * 4, qf[g]);
            #pragma unroll
            for (int e = 0; e < 4; ++e) qf[g][e] *= scale_log2;
        }
    }

    for (int t = t0 + warp; t < t1; t += DEC_WARPS) {
        const size_t off = (size_t)t * KVH * HD + (size_t)kvh * HD + lane * 4;
        float kf[4], vf[4];
        load4(k + off, kf);
        load4(v + off, vf);
        #pragma unroll
        for (int g = 0; g < DEC_MAXG; ++g) {
            if (g < G) {
                float s = qf[g][0] * kf[0] + qf[g][1] * kf[1] + qf[g][2] * kf[2] + qf[g][3] * kf[3];
                s = warp_sum(s);                              // same value in every lane
                const float mn = fmaxf(m[g], s);
                const float a = exp2f(m[g] - mn);             // 0 on the first token (m = -inf)
                const float p = exp2f(s - mn);
                l[g] = l[g] * a + p;
                #pragma unroll
                for (int e = 0; e < 4; ++e) acc[g][e] = acc[g][e] * a + p * vf[e];
                m[g] = mn;
            }
        }
    }

    #pragma unroll
    for (int g = 0; g < DEC_MAXG; ++g) {
        if (g < G) {
            if (lane == 0) { sm_m[warp][g] = m[g]; sm_l[warp][g] = l[g]; }
            #pragma unroll
            for (int e = 0; e < 4; ++e) sm_acc[warp][g][lane * 4 + e] = acc[g][e];
        }
    }
    __syncthreads();

    // merge the 4 warps; thread d owns output dim d
    const int d = threadIdx.x;
    for (int g = 0; g < G; ++g) {
        float M = -INFINITY;
        #pragma unroll
        for (int w = 0; w < DEC_WARPS; ++w) M = fmaxf(M, sm_m[w][g]);
        float L = 0.f, A = 0.f;
        if (M != -INFINITY) {
            #pragma unroll
            for (int w = 0; w < DEC_WARPS; ++w) {
                if (sm_m[w][g] != -INFINITY) {
                    const float f = exp2f(sm_m[w][g] - M);
                    L += sm_l[w][g] * f;
                    A += sm_acc[w][g][d] * f;
                }
            }
        }
        const int head = kvh * G + g;
        pacc[((size_t)head * nsplit + split) * HD + d] = A;
        if (d == 0) { pm[head * nsplit + split] = M; pl[head * nsplit + split] = L; }
    }
}

// Grid (H), block HD: out[h, d] = sum_s acc_s * 2^(m_s - M) / sum_s l_s * 2^(m_s - M)
__global__ void __launch_bounds__(HD)
attn_decode_combine(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ pacc,
                    half* __restrict__ out, int nsplit) {
    const int head = blockIdx.x, d = threadIdx.x;
    float M = -INFINITY;
    for (int s = 0; s < nsplit; ++s) M = fmaxf(M, pm[head * nsplit + s]);
    float L = 0.f, A = 0.f;
    for (int s = 0; s < nsplit; ++s) {
        const float ms = pm[head * nsplit + s];
        if (ms != -INFINITY) {
            const float f = exp2f(ms - M);
            L += pl[head * nsplit + s] * f;
            A += pacc[((size_t)head * nsplit + s) * HD + d] * f;
        }
    }
    out[(size_t)head * HD + d] = __float2half(A / L);
}

static inline int dec_nsplit(int T) {
    return std::min(DEC_MAX_SPLIT, std::max(1, (T + DEC_MIN_CHUNK - 1) / DEC_MIN_CHUNK));
}

// ---- decode v2 -----------------------------------------------------------------------
// A block has 8 half-warps; a half-warp (16 lanes) owns one token at a time and each lane holds 8 of
// the 128 dims (one 16-byte load of K and of V). Dot products reduce over 16 lanes (4 shuffles). Each
// half-warp issues U tokens' loads before using any, so 2U x 16 B per lane are in flight.
// Templated on G (query heads per KV head) to keep the per-lane state in registers.
constexpr int DEC2_HW = DEC_THREADS / 16;   // 8 half-warps
constexpr int DEC2_U = 2;

__device__ __forceinline__ void unpack8(const uint4& u, float f[8]) {
    const half2* h = reinterpret_cast<const half2*>(&u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) { float2 x = __half22float2(h[i]); f[2 * i] = x.x; f[2 * i + 1] = x.y; }
}

template <int G>
__global__ void __launch_bounds__(DEC_THREADS)
attn_decode_partial2(const half* __restrict__ q, const half* __restrict__ k, const half* __restrict__ v,
                     float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc,
                     int T, int KVH, int chunk, int nsplit, float scale_log2) {
    __shared__ float sm_m[DEC2_HW][G];
    __shared__ float sm_l[DEC2_HW][G];
    __shared__ float sm_acc[DEC2_HW][G][HD];

    const int kvh = blockIdx.x, split = blockIdx.y;
    const int hw = threadIdx.x >> 4, l16 = threadIdx.x & 15;
    const int t0 = split * chunk, t1 = min(T, t0 + chunk);

    float qf[G][8], m[G], l[G], acc[G][8];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        m[g] = -INFINITY; l[g] = 0.f;
        uint4 qu = *reinterpret_cast<const uint4*>(q + (size_t)(kvh * G + g) * HD + l16 * 8);
        unpack8(qu, qf[g]);
        #pragma unroll
        for (int e = 0; e < 8; ++e) { qf[g][e] *= scale_log2; acc[g][e] = 0.f; }
    }

    for (int base = t0; base < t1; base += DEC2_HW * DEC2_U) {
        uint4 kr[DEC2_U], vr[DEC2_U];
        bool valid[DEC2_U];
        #pragma unroll
        for (int u = 0; u < DEC2_U; ++u) {              // issue all loads first
            const int t = base + hw + DEC2_HW * u;
            valid[u] = t < t1;
            kr[u] = make_uint4(0, 0, 0, 0); vr[u] = make_uint4(0, 0, 0, 0);
            if (valid[u]) {
                const size_t off = (size_t)t * KVH * HD + (size_t)kvh * HD + l16 * 8;
                kr[u] = *reinterpret_cast<const uint4*>(k + off);
                vr[u] = *reinterpret_cast<const uint4*>(v + off);
            }
        }
        #pragma unroll
        for (int u = 0; u < DEC2_U; ++u) {
            float kf[8], vf[8];
            unpack8(kr[u], kf); unpack8(vr[u], vf);
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                float s = 0.f;
                #pragma unroll
                for (int e = 0; e < 8; ++e) s += qf[g][e] * kf[e];
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);  // within 16 lanes
                if (!valid[u]) s = -INFINITY;
                const float mn = fmaxf(m[g], s);
                const float a = (m[g] == -INFINITY) ? 0.f : exp2f(m[g] - mn);
                const float p = (s == -INFINITY) ? 0.f : exp2f(s - mn);
                l[g] = l[g] * a + p;
                #pragma unroll
                for (int e = 0; e < 8; ++e) acc[g][e] = acc[g][e] * a + p * vf[e];
                m[g] = mn;
            }
        }
    }

    #pragma unroll
    for (int g = 0; g < G; ++g) {
        if (l16 == 0) { sm_m[hw][g] = m[g]; sm_l[hw][g] = l[g]; }
        #pragma unroll
        for (int e = 0; e < 8; ++e) sm_acc[hw][g][l16 * 8 + e] = acc[g][e];
    }
    __syncthreads();

    const int d = threadIdx.x;                           // 128 threads == HD
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        float M = -INFINITY;
        #pragma unroll
        for (int w = 0; w < DEC2_HW; ++w) M = fmaxf(M, sm_m[w][g]);
        float L = 0.f, A = 0.f;
        if (M != -INFINITY) {
            #pragma unroll
            for (int w = 0; w < DEC2_HW; ++w) {
                if (sm_m[w][g] != -INFINITY) {
                    const float f = exp2f(sm_m[w][g] - M);
                    L += sm_l[w][g] * f;
                    A += sm_acc[w][g][d] * f;
                }
            }
        }
        const int head = kvh * G + g;
        pacc[((size_t)head * nsplit + split) * HD + d] = A;
        if (d == 0) { pm[head * nsplit + split] = M; pl[head * nsplit + split] = L; }
    }
}

// ======================================================================================
// Prefill
// ======================================================================================
constexpr int PF_BQ = 64, PF_BK = 32, PF_THREADS = 128;
constexpr int PF_LD = HD + 8;       // smem row stride in halves (272 B): conflict-free fragment loads
constexpr int PF_SLD = PF_BK + 4;   // fp32 score scratch stride
constexpr int PF_PLD = PF_BK + 8;   // fp16 P stride

__global__ void __launch_bounds__(PF_THREADS)
attn_prefill(const half* __restrict__ Q, const half* __restrict__ K, const half* __restrict__ V,
             half* __restrict__ O, int S, int T, int H, int KVH, float scale_log2) {
    // kv_s[0] = K tile, kv_s[1] = V tile; before the loops the same 34 KB stages the Q tile (64 x LD).
    __shared__ __align__(128) half kv_s[2][PF_BK * PF_LD];
    __shared__ __align__(128) float s_s[PF_THREADS / 32][16 * PF_SLD];
    __shared__ __align__(128) half p_s[PF_THREADS / 32][16 * PF_PLD];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int h = blockIdx.y, kvh = h / (H / KVH);
    const int q0 = blockIdx.x * PF_BQ;
    half* Ks = kv_s[0];
    half* Vs = kv_s[1];

    // ---- stage Q (zero-padded past S) and pull this warp's 16 rows into registers ----
    {
        half* Qs = &kv_s[0][0];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = tid + i * PF_THREADS, row = idx >> 4, c = (idx & 15) * 8, s = q0 + row;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (s < S) val = *reinterpret_cast<const uint4*>(Q + ((size_t)s * H + h) * HD + c);
            *reinterpret_cast<uint4*>(Qs + row * PF_LD + c) = val;
        }
        __syncthreads();
    }
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> qa[HD / 16];
    #pragma unroll
    for (int kk = 0; kk < HD / 16; ++kk)
        wmma::load_matrix_sync(qa[kk], &kv_s[0][0] + (warp * 16) * PF_LD + kk * 16, PF_LD);
    __syncthreads();

    const int r = lane >> 1, hf = lane & 1;                // this lane's score row and column half
    const int srow = q0 + warp * 16 + r;                   // query index of that row
    const int qpos = T - S + srow;                         // its absolute position

    // keys this block can ever need: up to the last valid query's position
    const int qlast = min(S - 1, q0 + PF_BQ - 1);
    const int nkeys = min(T, T - S + qlast + 1);
    const int ntiles = (nkeys + PF_BK - 1) / PF_BK;

    auto load_tile = [&](const half* src, half* dst, int kt) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * PF_THREADS, row = idx >> 4, c = (idx & 15) * 8, t = kt * PF_BK + row;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (t < T) val = *reinterpret_cast<const uint4*>(src + (size_t)t * KVH * HD + (size_t)kvh * HD + c);
            *reinterpret_cast<uint4*>(dst + row * PF_LD + c) = val;
        }
    };
    // S = Q K^T for this warp's 16 rows x 32 keys, left in s_s[warp] (fp32, unscaled)
    auto scores = [&]() {
        #pragma unroll
        for (int j = 0; j < PF_BK / 16; ++j) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            #pragma unroll
            for (int kk = 0; kk < HD / 16; ++kk) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> kb;
                wmma::load_matrix_sync(kb, Ks + (j * 16) * PF_LD + kk * 16, PF_LD);
                wmma::mma_sync(acc, qa[kk], kb, acc);
            }
            wmma::store_matrix_sync(&s_s[warp][j * 16], acc, PF_SLD, wmma::mem_row_major);
        }
        __syncwarp();
    };

    // ---- pass 1: row max of the masked, scaled scores ----
    float m = -INFINITY;
    for (int kt = 0; kt < ntiles; ++kt) {
        __syncthreads();
        load_tile(K, Ks, kt);
        __syncthreads();
        scores();
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
            const int col = hf * 16 + c, kpos = kt * PF_BK + col;
            if (kpos < T && kpos <= qpos) m = fmaxf(m, s_s[warp][r * PF_SLD + col] * scale_log2);
        }
        __syncwarp();
    }
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));       // the two lanes of a row agree

    // ---- pass 2: P = exp(S - m), l = sum P, O += P V ----
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> oa[HD / 16];
    #pragma unroll
    for (int dn = 0; dn < HD / 16; ++dn) wmma::fill_fragment(oa[dn], 0.0f);
    float l = 0.f;

    for (int kt = 0; kt < ntiles; ++kt) {
        __syncthreads();
        load_tile(K, Ks, kt);
        load_tile(V, Vs, kt);
        __syncthreads();
        scores();
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
            const int col = hf * 16 + c, kpos = kt * PF_BK + col;
            float p = 0.f;
            if (kpos < T && kpos <= qpos) p = exp2f(s_s[warp][r * PF_SLD + col] * scale_log2 - m);
            l += p;
            p_s[warp][r * PF_PLD + col] = __float2half(p);
        }
        __syncwarp();
        #pragma unroll
        for (int kk = 0; kk < PF_BK / 16; ++kk) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> pa;
            wmma::load_matrix_sync(pa, &p_s[warp][kk * 16], PF_PLD);
            #pragma unroll
            for (int dn = 0; dn < HD / 16; ++dn) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> vb;
                wmma::load_matrix_sync(vb, Vs + (kk * 16) * PF_LD + dn * 16, PF_LD);
                wmma::mma_sync(oa[dn], pa, vb, oa[dn]);
            }
        }
    }
    l += __shfl_xor_sync(0xffffffffu, l, 1);
    const float inv = 1.0f / l;

    // ---- epilogue: stage each 16x16 fp32 fragment through smem, scale by 1/l, write 16 B per lane ----
    __syncwarp();
    #pragma unroll
    for (int dn = 0; dn < HD / 16; ++dn) {
        wmma::store_matrix_sync(&s_s[warp][0], oa[dn], PF_SLD, wmma::mem_row_major);
        __syncwarp();
        if (srow < S) {
            __align__(16) half out[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) out[e] = __float2half(s_s[warp][r * PF_SLD + hf * 8 + e] * inv);
            *reinterpret_cast<uint4*>(O + ((size_t)srow * H + h) * HD + dn * 16 + hf * 8) =
                *reinterpret_cast<uint4*>(out);
        }
        __syncwarp();
    }
}

// ---- prefill v2: single-pass flash attention with mma.sync.m16n8k8 ---------------------
// Fragment layouts (PTX ISA, m16n8k8, f16 inputs, f32 accumulate), g = lane / 4, t = lane % 4:
//   A (16x8, row):  reg0 = {A[g][2t], A[g][2t+1]}, reg1 = {A[g+8][2t], A[g+8][2t+1]}
//   B (8x8, col):   reg0 = {B[2t][g], B[2t+1][g]}
//   C (16x8):       c0,c1 = C[g][2t], C[g][2t+1];  c2,c3 = C[g+8][2t], C[g+8][2t+1]
// The S tile (C layout, 8 keys) is exactly the A layout for the P @ V product over those 8 keys, so P
// never leaves registers. K as the B operand of Q K^T is a plain (non-transposed) ldmatrix of the K tile
// (rows are keys, lane gets K[key g][d 2t, 2t+1]); V as the B operand of P V needs ldmatrix.trans
// (lane gets V[key 2t, 2t+1][d g]). A row lives in the 4 lanes with the same g, so row max/sum are
// shuffles over lane ^ 1 and lane ^ 2, and rescaling the O accumulator by exp(m_old - m_new) is a
// per-register multiply: rows g (c0,c1) and g+8 (c2,c3).
__device__ __forceinline__ void mma_m16n8k8(float c[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], const void* p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t r[4], const void* p) {
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
    half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&h);
}

__global__ void __launch_bounds__(PF_THREADS)
attn_prefill_fa(const half* __restrict__ Q, const half* __restrict__ K, const half* __restrict__ V,
                half* __restrict__ O, int S, int T, int H, int KVH, float scale_log2) {
    // K tile, V tile (32 keys x 136 halves each); the same 17 KB first stages the 64-row Q tile.
    __shared__ __align__(128) half kv_s[2][PF_BK * PF_LD];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int h = blockIdx.y, kvh = h / (H / KVH);
    const int q0 = blockIdx.x * PF_BQ;
    half* Ks = kv_s[0];
    half* Vs = kv_s[1];

    {
        half* Qs = &kv_s[0][0];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = tid + i * PF_THREADS, row = idx >> 4, c = (idx & 15) * 8, s = q0 + row;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (s < S) val = *reinterpret_cast<const uint4*>(Q + ((size_t)s * H + h) * HD + c);
            *reinterpret_cast<uint4*>(Qs + row * PF_LD + c) = val;
        }
    }
    __syncthreads();
    uint32_t qa[HD / 8][2];                                   // A fragments of this warp's 16 query rows
    {
        const half* Qs = &kv_s[0][0];
        #pragma unroll
        for (int ks = 0; ks < HD / 8; ++ks) {
            qa[ks][0] = *reinterpret_cast<const uint32_t*>(Qs + (warp * 16 + g) * PF_LD + ks * 8 + 2 * t);
            qa[ks][1] = *reinterpret_cast<const uint32_t*>(Qs + (warp * 16 + g + 8) * PF_LD + ks * 8 + 2 * t);
        }
    }
    __syncthreads();

    const int row0 = q0 + warp * 16 + g, row1 = row0 + 8;      // query rows this lane holds
    const int qpos0 = T - S + row0, qpos1 = T - S + row1;

    const int qlast = min(S - 1, q0 + PF_BQ - 1);
    const int nkeys = min(T, T - S + qlast + 1);
    const int ntiles = (nkeys + PF_BK - 1) / PF_BK;

    float oa[HD / 8][4];
    #pragma unroll
    for (int i = 0; i < HD / 8; ++i) { oa[i][0] = oa[i][1] = oa[i][2] = oa[i][3] = 0.f; }
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

    for (int kt = 0; kt < ntiles; ++kt) {
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * PF_THREADS, row = idx >> 4, c = (idx & 15) * 8, kr = kt * PF_BK + row;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (kr < T) {
                const size_t off = (size_t)kr * KVH * HD + (size_t)kvh * HD + c;
                kv = *reinterpret_cast<const uint4*>(K + off);
                vv = *reinterpret_cast<const uint4*>(V + off);
            }
            *reinterpret_cast<uint4*>(Ks + row * PF_LD + c) = kv;
            *reinterpret_cast<uint4*>(Vs + row * PF_LD + c) = vv;
        }
        __syncthreads();

        // S = Q K^T: 4 key sub-tiles of 8, D = 128 as 16 k-steps (4 ldmatrix.x4 of 4 k-steps each)
        float sc[PF_BK / 8][4];
        #pragma unroll
        for (int j = 0; j < PF_BK / 8; ++j) {
            sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
            #pragma unroll
            for (int kq = 0; kq < HD / 32; ++kq) {
                uint32_t b[4];
                ldmatrix_x4(b, Ks + (j * 8 + (lane & 7)) * PF_LD + kq * 32 + 8 * (lane >> 3));
                #pragma unroll
                for (int e = 0; e < 4; ++e) mma_m16n8k8(sc[j], qa[kq * 4 + e][0], qa[kq * 4 + e][1], b[e]);
            }
        }

        // masked, scaled scores; tile row max for rows g and g+8 (shared by the 4 lanes of a row)
        float tm0 = -INFINITY, tm1 = -INFINITY;
        #pragma unroll
        for (int j = 0; j < PF_BK / 8; ++j) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int key = kt * PF_BK + j * 8 + 2 * t + (e & 1);
                const int qp = (e >> 1) ? qpos1 : qpos0;
                float sv = sc[j][e] * scale_log2;
                if (key >= T || key > qp) sv = -INFINITY;
                sc[j][e] = sv;
                if (e >> 1) tm1 = fmaxf(tm1, sv); else tm0 = fmaxf(tm0, sv);
            }
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
        const float mn0 = fmaxf(m0, tm0), mn1 = fmaxf(m1, tm1);
        const float sf0 = (mn0 == -INFINITY) ? 0.f : mn0, sf1 = (mn1 == -INFINITY) ? 0.f : mn1;
        const float al0 = exp2f(m0 - sf0), al1 = exp2f(m1 - sf1);      // 0 while m is still -inf
        m0 = mn0; m1 = mn1;
        l0 *= al0; l1 *= al1;
        #pragma unroll
        for (int i = 0; i < HD / 8; ++i) { oa[i][0] *= al0; oa[i][1] *= al0; oa[i][2] *= al1; oa[i][3] *= al1; }

        uint32_t pa[PF_BK / 8][2];
        #pragma unroll
        for (int j = 0; j < PF_BK / 8; ++j) {
            const float p0 = exp2f(sc[j][0] - sf0), p1 = exp2f(sc[j][1] - sf0);   // exp2(-inf) = 0
            const float p2 = exp2f(sc[j][2] - sf1), p3 = exp2f(sc[j][3] - sf1);
            l0 += p0 + p1; l1 += p2 + p3;                                    // lane partial; summed at the end
            pa[j][0] = pack_half2(p0, p1);
            pa[j][1] = pack_half2(p2, p3);
        }

        // O += P V: for each 8-wide d tile, one ldmatrix.x4.trans gives the B fragments of the 4 key sub-tiles
        #pragma unroll
        for (int dn = 0; dn < HD / 8; ++dn) {
            uint32_t b[4];
            ldmatrix_x4_trans(b, Vs + (8 * (lane >> 3) + (lane & 7)) * PF_LD + dn * 8);
            #pragma unroll
            for (int j = 0; j < PF_BK / 8; ++j) mma_m16n8k8(oa[dn], pa[j][0], pa[j][1], b[j]);
        }
    }

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float inv0 = l0 > 0.f ? 1.0f / l0 : 0.f, inv1 = l1 > 0.f ? 1.0f / l1 : 0.f;
    #pragma unroll
    for (int dn = 0; dn < HD / 8; ++dn) {
        if (row0 < S)
            *reinterpret_cast<uint32_t*>(O + ((size_t)row0 * H + h) * HD + dn * 8 + 2 * t) =
                pack_half2(oa[dn][0] * inv0, oa[dn][1] * inv0);
        if (row1 < S)
            *reinterpret_cast<uint32_t*>(O + ((size_t)row1 * H + h) * HD + dn * 8 + 2 * t) =
                pack_half2(oa[dn][2] * inv1, oa[dn][3] * inv1);
    }
}

// ======================================================================================
// Launchers and PyTorch entry
// ======================================================================================
void attn_prefill_launch(const half* q, const half* k, const half* v, half* o, int S, int T, int H, int KVH) {
    dim3 grid((S + PF_BQ - 1) / PF_BQ, H);
    attn_prefill<<<grid, PF_THREADS, 0, c10::cuda::getCurrentCUDAStream()>>>(
        q, k, v, o, S, T, H, KVH, rsqrtf((float)HD) * LOG2E);
}

void attn_decode_launch(const half* q, const half* k, const half* v, half* o, float* ws,
                        int T, int H, int KVH) {
    const int G = H / KVH;
    const int nsplit = dec_nsplit(T);
    const int chunk = (T + nsplit - 1) / nsplit;
    float* pm = ws;
    float* pl = ws + (size_t)H * nsplit;
    float* pacc = ws + 2 * (size_t)H * nsplit;
    cudaStream_t st = c10::cuda::getCurrentCUDAStream();
    attn_decode_partial<<<dim3(KVH, nsplit), DEC_THREADS, 0, st>>>(
        q, k, v, pm, pl, pacc, T, KVH, G, chunk, nsplit, rsqrtf((float)HD) * LOG2E);
    attn_decode_combine<<<H, HD, 0, st>>>(pm, pl, pacc, o, nsplit);
}

void attn_decode2_launch(const half* q, const half* k, const half* v, half* o, float* ws,
                         int T, int H, int KVH) {
    const int G = H / KVH;
    const int nsplit = dec_nsplit(T);
    const int chunk = (T + nsplit - 1) / nsplit;
    float* pm = ws;
    float* pl = ws + (size_t)H * nsplit;
    float* pacc = ws + 2 * (size_t)H * nsplit;
    cudaStream_t st = c10::cuda::getCurrentCUDAStream();
    const dim3 grid(KVH, nsplit);
    const float sl2 = rsqrtf((float)HD) * LOG2E;
    switch (G) {
        case 1: attn_decode_partial2<1><<<grid, DEC_THREADS, 0, st>>>(q, k, v, pm, pl, pacc, T, KVH, chunk, nsplit, sl2); break;
        case 2: attn_decode_partial2<2><<<grid, DEC_THREADS, 0, st>>>(q, k, v, pm, pl, pacc, T, KVH, chunk, nsplit, sl2); break;
        case 4: attn_decode_partial2<4><<<grid, DEC_THREADS, 0, st>>>(q, k, v, pm, pl, pacc, T, KVH, chunk, nsplit, sl2); break;
        case 8: attn_decode_partial2<8><<<grid, DEC_THREADS, 0, st>>>(q, k, v, pm, pl, pacc, T, KVH, chunk, nsplit, sl2); break;
        default: TORCH_CHECK(false, "decode v2 supports H/KVH in {1, 2, 4, 8}");
    }
    attn_decode_combine<<<H, HD, 0, st>>>(pm, pl, pacc, o, nsplit);
}

void attn_prefill_fa_launch(const half* q, const half* k, const half* v, half* o, int S, int T, int H, int KVH) {
    dim3 grid((S + PF_BQ - 1) / PF_BQ, H);
    attn_prefill_fa<<<grid, PF_THREADS, 0, c10::cuda::getCurrentCUDAStream()>>>(
        q, k, v, o, S, T, H, KVH, rsqrtf((float)HD) * LOG2E);
}

// PyTorch entry: q [S, H, 128], k and v [T, KVH, 128], all fp16 CUDA, T >= S -> [S, H, 128].
// mode 0 = auto (S == 1 decode v2, else prefill v2); 1 = decode v2; 2 = prefill v1 (two-pass WMMA);
// 3 = prefill v2 (single-pass mma.sync); 4 = decode v1. Decode modes need S == 1.
torch::Tensor attention(torch::Tensor q, torch::Tensor k, torch::Tensor v, int64_t mode) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "q, k, v must be CUDA");
    TORCH_CHECK(q.scalar_type() == torch::kHalf && k.scalar_type() == torch::kHalf &&
                v.scalar_type() == torch::kHalf, "q, k, v must be fp16");
    TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3, "q [S,H,D], k/v [T,KVH,D]");
    const int S = (int)q.size(0), H = (int)q.size(1), T = (int)k.size(0), KVH = (int)k.size(1);
    TORCH_CHECK(q.size(2) == HD && k.size(2) == HD && v.size(2) == HD, "head_dim must be 128");
    TORCH_CHECK(v.size(0) == T && v.size(1) == KVH, "k and v shapes differ");
    TORCH_CHECK(H % KVH == 0 && H / KVH <= DEC_MAXG, "H must be a multiple of KVH, group <= 8");
    TORCH_CHECK(S >= 1 && T >= S, "need 1 <= S <= T");
    auto qc = q.contiguous(), kc = k.contiguous(), vc = v.contiguous();
    auto out = torch::empty({S, H, HD}, q.options());
    const half* qp = reinterpret_cast<const half*>(qc.data_ptr<at::Half>());
    const half* kp = reinterpret_cast<const half*>(kc.data_ptr<at::Half>());
    const half* vp = reinterpret_cast<const half*>(vc.data_ptr<at::Half>());
    half* op = reinterpret_cast<half*>(out.data_ptr<at::Half>());

    TORCH_CHECK(mode >= 0 && mode <= 4, "mode must be 0..4");
    const int G = H / KVH;
    const bool v2_decode_ok = (G == 1 || G == 2 || G == 4 || G == 8);
    const bool decode = (mode == 1) || (mode == 4) || (mode == 0 && S == 1);
    if (decode) {
        TORCH_CHECK(S == 1, "decode kernels need S == 1");
        const int nsplit = dec_nsplit(T);
        auto ws = torch::empty({(int64_t)H * nsplit * (HD + 2)}, q.options().dtype(torch::kFloat));
        if (mode == 1 || (mode == 0 && v2_decode_ok))
            attn_decode2_launch(qp, kp, vp, op, ws.data_ptr<float>(), T, H, KVH);
        else
            attn_decode_launch(qp, kp, vp, op, ws.data_ptr<float>(), T, H, KVH);
    } else if (mode == 3 || mode == 0) {
        attn_prefill_fa_launch(qp, kp, vp, op, S, T, H, KVH);
    } else {
        attn_prefill_launch(qp, kp, vp, op, S, T, H, KVH);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("attention", &attention, py::arg("q"), py::arg("k"), py::arg("v"), py::arg("mode") = 0);
}
