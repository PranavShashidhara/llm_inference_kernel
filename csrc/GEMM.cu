#include <stdio.h> 
#include <cuda_fp16.h> 
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h> 

constexpr int TILE = 16; 

__global__ void gemm(const half* __restrict__ X, 
                        const half* __restrict__ W, 
                        half* __restrict__ Y, int M, int N, int K){
                            int m = blockIdx.y * blockDim.y + threadIdx.y; 
                            int n = blockIdx.x * blockDim.x + threadIdx.x; 
                            if (m >= M || n >= N) return;
                            float acc = 0.0f;
                            for(int k = 0; k < K; k++)
                            {
                                acc += __half2float(X[m*K + k]) * __half2float(W[n*K + k]);
                            }
                            Y[m*N+n]= __float2half(acc);
                        }

void gemm_launch(const half* X, const half* W, half* Y, int M, int N, int K){
                            dim3 block (TILE, TILE); 
                            dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE); 
                            gemm<<<grid, block, 0, c10::cuda::getCurrentCUDAStream()>>>(X, W, Y, M, N, K);
                        }


__global__ void gemm_shared(const half* __restrict__ X,
                            const half* __restrict__ W,
                            half* __restrict__ Y, int M, int N, int K) {
    __shared__ half Xs[TILE][TILE];
    __shared__ half Ws[TILE][TILE];

    int ty = threadIdx.y;
    int tx = threadIdx.x;
    int m = blockIdx.y * TILE + ty;   // output row
    int n = blockIdx.x * TILE + tx;   // output column
    int wrow = blockIdx.x * TILE + ty; // W row this thread loads into the tile

    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += TILE) {
        // Each thread copies one element of X and one of W into shared memory.
        // The column (along K) this thread loads in the current K-tile:
        int kcol = k0 + tx;
        bool k_ok = kcol < K;                       // last K-tile may run past K

        // X tile: row m of X, column kcol. Out-of-range -> 0 so it adds nothing to the dot product.
        half x_val = __float2half(0.0f);
        if (m < M && k_ok)
            x_val = X[m * K + kcol];
        Xs[ty][tx] = x_val;

        // W tile: row wrow of W, column kcol (W is [N, K], so rows of W are output columns).
        half w_val = __float2half(0.0f);
        if (wrow < N && k_ok)
            w_val = W[wrow * K + kcol];
        Ws[ty][tx] = w_val;
        __syncthreads();

        for (int kk = 0; kk < TILE; kk++)
            acc += __half2float(Xs[ty][kk]) * __half2float(Ws[tx][kk]);
        __syncthreads();
    }

    if (m < M && n < N)
        Y[m * N + n] = __float2half(acc);
}

void gemm_shared_launch(const half* X, const half* W, half* Y, int M, int N, int K) {
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    gemm_shared<<<grid, block, 0, c10::cuda::getCurrentCUDAStream()>>>(X, W, Y, M, N, K);
}


// ======================================================================================
// Tensor-core GEMM for Turing (sm_75, RTX 2080 Ti):  Y[M,N] = X[M,K] @ W[N,K]^T
//
//  * 128x128xBK block tile (BK=32 by default, see TC_BK), 8 warps (2 along M x 4 along N), each warp owns 64x32 of Y
//    = 4x2 WMMA 16x16x16 fragments, fp16 inputs, fp32 accumulate.
//  * W is [N,K] row-major, i.e. exactly a col-major K x N matrix_b: no transpose needed.
//  * 128-bit global loads, register-staged double buffering (Turing has no cp.async):
//    the next K-tile is fetched into registers while the current one feeds the MMAs.
//  * Smem rows padded BK -> BK+8 halves to avoid bank conflicts on ldmatrix-style reads.
//  * Requires K % 8 == 0 and N % 8 == 0 (16-byte vectors); M is arbitrary.
//    Otherwise gemm_tc_launch falls back to gemm_shared.
// ======================================================================================
#include <mma.h>
#include <cstdint>
using namespace nvcuda;

constexpr int TC_BM = 128, TC_BN = 128;
constexpr int TC_BK = 32;                 // K-tile. 16 fits 2 blocks/SM but measured ~5% slower (docs/gemm_tuning.md)
static_assert(TC_BK == 16 || TC_BK == 32, "TC_BK must be 16 or 32 (WMMA k=16, 16 B vectors)");
constexpr int TC_LD = TC_BK + 8;          // padded smem row stride (halves): 48 B (BK=16) / 80 B (BK=32), both conflict-free
constexpr int TC_THREADS = 256;
constexpr int TC_TPR = TC_BK / 8;                       // threads per tile row (8 halves each)
constexpr int TC_ROWS_PER_PASS = TC_THREADS / TC_TPR;   // 128 (BK=16) / 64 (BK=32)
constexpr int TC_PASSES = TC_BM / TC_ROWS_PER_PASS;     // 1 / 2

__global__ void __launch_bounds__(TC_THREADS, 2)
gemm_tc(const half* __restrict__ X, const half* __restrict__ W,
        half* __restrict__ Y, int M, int N, int K) {
    __shared__ __align__(128) half smem[2][2][TC_BM * TC_LD];   // [stage][A/B][row*LD+k], 40 KB at BK=32, 24 KB at BK=16

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2;      // 0..1  -> 64 rows each
    const int wn = warp & 3;       // 0..3  -> 32 cols each
    const int bm = blockIdx.y * TC_BM, bn = blockIdx.x * TC_BN;

    // each thread moves TC_PASSES uint4 of A and of B per K-tile
    const int lrow = tid / TC_TPR;
    const int lcol = (tid % TC_TPR) * 8;
    uint4 ra[TC_PASSES], rb[TC_PASSES];

    auto gload = [&](int k0) {
        #pragma unroll
        for (int j = 0; j < TC_PASSES; ++j) {
            int r = lrow + j * TC_ROWS_PER_PASS;
            bool kin = (k0 + lcol) < K;
            ra[j] = (kin && bm + r < M) ? *reinterpret_cast<const uint4*>(X + (size_t)(bm + r) * K + k0 + lcol)
                                        : make_uint4(0, 0, 0, 0);
            rb[j] = (kin && bn + r < N) ? *reinterpret_cast<const uint4*>(W + (size_t)(bn + r) * K + k0 + lcol)
                                        : make_uint4(0, 0, 0, 0);
        }
    };
    auto sstore = [&](int s) {
        #pragma unroll
        for (int j = 0; j < TC_PASSES; ++j) {
            int r = lrow + j * TC_ROWS_PER_PASS;
            *reinterpret_cast<uint4*>(&smem[s][0][r * TC_LD + lcol]) = ra[j];
            *reinterpret_cast<uint4*>(&smem[s][1][r * TC_LD + lcol]) = rb[j];
        }
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    const int ktiles = (K + TC_BK - 1) / TC_BK;
    gload(0);
    sstore(0);

    for (int kt = 0; kt < ktiles; ++kt) {
        const int cur = kt & 1;
        __syncthreads();                       // tile kt visible; everyone done with buffer cur^1
        if (kt + 1 < ktiles) gload((kt + 1) * TC_BK);   // global latency overlaps the MMAs below

        const half* As = smem[cur][0];
        const half* Bs = smem[cur][1];
        #pragma unroll
        for (int kk = 0; kk < TC_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa[4];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb[2];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                wmma::load_matrix_sync(fa[i], As + (wm * 64 + i * 16) * TC_LD + kk, TC_LD);
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                wmma::load_matrix_sync(fb[j], Bs + (wn * 32 + j * 16) * TC_LD + kk, TC_LD);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                    wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        if (kt + 1 < ktiles) sstore(cur ^ 1);
    }

    // Epilogue: stage each 16x16 fp32 fragment through smem, convert, write 16 B per lane.
    __syncthreads();
    float* scratch = reinterpret_cast<float*>(&smem[0][0][0]) + warp * 256;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::store_matrix_sync(scratch, acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            int r = lane >> 1, c = (lane & 1) * 8;
            int gm = bm + wm * 64 + i * 16 + r;
            int gn = bn + wn * 32 + j * 16 + c;
            if (gm < M && gn < N) {            // N % 8 == 0 so the whole vector is in range
                __align__(16) half out[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) out[e] = __float2half(scratch[r * 16 + c + e]);
                *reinterpret_cast<uint4*>(Y + (size_t)gm * N + gn) = *reinterpret_cast<uint4*>(out);
            }
            __syncwarp();
        }
    }
}

// ======================================================================================
// Variant 1: gemm_tc2 = the same 128x128x32 tile, loaders and register-staged double buffering as
// gemm_tc, but the fragments are read with ldmatrix and fed to mma.sync.m16n8k8 directly instead of going
// through wmma::load_matrix_sync / wmma::mma_sync. Why: the measured gap to cuBLAS grows with matrix
// size and BK=16 (more occupancy) did not help, which points at the inner loop. WMMA turns each fragment
// load into several shared-memory loads; ldmatrix.x4 loads four 8x8 fragments in one instruction.
//
// Fragment layouts (PTX ISA, m16n8k8 f16 -> f32), g = lane / 4, t = lane % 4:
//   A 16x8 (row): reg0 = {A[g][2t], A[g][2t+1]}, reg1 = {A[g+8][2t], A[g+8][2t+1]}
//   B  8x8 (col): reg0 = {B[2t][g], B[2t+1][g]}   (B[k][n]; here W[n][k] is row-major so it is a plain ldmatrix)
//   C 16x8:       c0,c1 = C[g][2t..2t+1];  c2,c3 = C[g+8][2t..2t+1]
// Warp tile 64x32 = 4 m16 tiles x 4 n8 tiles; per k16 step: 4 ldmatrix.x4 for A, 2 for B, 32 MMAs.
// ======================================================================================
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

__global__ void __launch_bounds__(TC_THREADS, 1)
gemm_tc2(const half* __restrict__ X, const half* __restrict__ W,
         half* __restrict__ Y, int M, int N, int K) {
    __shared__ __align__(128) half smem[2][2][TC_BM * TC_LD];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int wm = warp >> 2, wn = warp & 3;
    const int bm = blockIdx.y * TC_BM, bn = blockIdx.x * TC_BN;

    const int lrow = tid / TC_TPR;
    const int lcol = (tid % TC_TPR) * 8;
    uint4 ra[TC_PASSES], rb[TC_PASSES];

    auto gload = [&](int k0) {
        #pragma unroll
        for (int j = 0; j < TC_PASSES; ++j) {
            int r = lrow + j * TC_ROWS_PER_PASS;
            bool kin = (k0 + lcol) < K;
            ra[j] = (kin && bm + r < M) ? *reinterpret_cast<const uint4*>(X + (size_t)(bm + r) * K + k0 + lcol)
                                        : make_uint4(0, 0, 0, 0);
            rb[j] = (kin && bn + r < N) ? *reinterpret_cast<const uint4*>(W + (size_t)(bn + r) * K + k0 + lcol)
                                        : make_uint4(0, 0, 0, 0);
        }
    };
    auto sstore = [&](int s) {
        #pragma unroll
        for (int j = 0; j < TC_PASSES; ++j) {
            int r = lrow + j * TC_ROWS_PER_PASS;
            *reinterpret_cast<uint4*>(&smem[s][0][r * TC_LD + lcol]) = ra[j];
            *reinterpret_cast<uint4*>(&smem[s][1][r * TC_LD + lcol]) = rb[j];
        }
    };

    float acc[4][4][4];                                   // [m16 tile][n8 tile][c0..c3]
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) { acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f; }

    const int ktiles = (K + TC_BK - 1) / TC_BK;
    gload(0);
    sstore(0);

    for (int kt = 0; kt < ktiles; ++kt) {
        const int cur = kt & 1;
        __syncthreads();
        if (kt + 1 < ktiles) gload((kt + 1) * TC_BK);

        const half* As = smem[cur][0];
        const half* Bs = smem[cur][1];
        #pragma unroll
        for (int kk = 0; kk < TC_BK; kk += 16) {
            uint32_t af[4][4], bf[2][4];
            // A: matrices (rows 0-7,k0) (rows 8-15,k0) (rows 0-7,k8) (rows 8-15,k8) -> reg0,reg1 of k-step 0, then k-step 1
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                ldmatrix_x4(af[i], As + (wm * 64 + i * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * TC_LD
                                      + kk + (lane >> 4) * 8);
            // B: matrices (n 0-7,k0) (n 0-7,k8) (n 8-15,k0) (n 8-15,k8) -> [n tile 2j: k-step 0, 1], [n tile 2j+1: k-step 0, 1]
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                ldmatrix_x4(bf[j], Bs + (wn * 32 + j * 16 + (lane >> 4) * 8 + (lane & 7)) * TC_LD
                                      + kk + ((lane >> 3) & 1) * 8);
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks)
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt)
                        mma_m16n8k8(acc[i][nt], af[i][ks * 2], af[i][ks * 2 + 1], bf[nt >> 1][(nt & 1) * 2 + ks]);
        }
        if (kt + 1 < ktiles) sstore(cur ^ 1);
    }

    // Epilogue straight from the C fragments: each lane writes half2 (4 B) for rows g and g+8.
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int gn = bn + wn * 32 + nt * 8 + 2 * t;          // N % 8 == 0, so gn + 1 < N when gn < N
            const int gm0 = bm + wm * 64 + i * 16 + g;
            if (gn < N) {
                if (gm0 < M)
                    *reinterpret_cast<half2*>(Y + (size_t)gm0 * N + gn) = __floats2half2_rn(acc[i][nt][0], acc[i][nt][1]);
                if (gm0 + 8 < M)
                    *reinterpret_cast<half2*>(Y + (size_t)(gm0 + 8) * N + gn) = __floats2half2_rn(acc[i][nt][2], acc[i][nt][3]);
            }
        }
    }
}

// variant 0 = gemm_tc (WMMA, the measured baseline), 1 = gemm_tc2 (ldmatrix + mma.sync)
void gemm_tc_launch(const half* X, const half* W, half* Y, int M, int N, int K, int variant) {
    if ((K & 7) || (N & 7)) { gemm_shared_launch(X, W, Y, M, N, K); return; }
    dim3 grid((N + TC_BN - 1) / TC_BN, (M + TC_BM - 1) / TC_BM);
    if (variant == 1)
        gemm_tc2<<<grid, TC_THREADS, 0, c10::cuda::getCurrentCUDAStream()>>>(X, W, Y, M, N, K);
    else
        gemm_tc<<<grid, TC_THREADS, 0, c10::cuda::getCurrentCUDAStream()>>>(X, W, Y, M, N, K);
}

// PyTorch entry: x [..., K] fp16, weight [N, K] fp16  ->  [..., N]   (== x @ weight.T)
torch::Tensor gemm_op(torch::Tensor x, torch::Tensor weight, int64_t variant) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kHalf, "x must be fp16 CUDA");
    TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == torch::kHalf && weight.dim() == 2,
                "weight must be 2-D fp16 CUDA");
    TORCH_CHECK(weight.size(1) == x.size(-1), "K mismatch");
    TORCH_CHECK(variant == 0 || variant == 1, "variant must be 0 (WMMA) or 1 (ldmatrix + mma.sync)");
    auto x2 = x.contiguous().view({-1, x.size(-1)});
    auto w = weight.contiguous();
    int M = (int)x2.size(0), K = (int)x2.size(1), N = (int)w.size(0);
    auto y = torch::empty({M, N}, x.options());
    gemm_tc_launch(reinterpret_cast<const half*>(x2.data_ptr<at::Half>()),
                   reinterpret_cast<const half*>(w.data_ptr<at::Half>()),
                   reinterpret_cast<half*>(y.data_ptr<at::Half>()), M, N, K, (int)variant);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto sizes = x.sizes().vec();
    sizes.back() = N;
    return y.view(sizes);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gemm", &gemm_op, pybind11::arg("x"), pybind11::arg("weight"), pybind11::arg("variant") = 0);
}
