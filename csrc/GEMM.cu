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
//  * 128x128x32 block tile, 8 warps (2 along M x 4 along N), each warp owns 64x32 of Y
//    = 4x2 WMMA 16x16x16 fragments, fp16 inputs, fp32 accumulate.
//  * W is [N,K] row-major, i.e. exactly a col-major K x N matrix_b: no transpose needed.
//  * 128-bit global loads, register-staged double buffering (Turing has no cp.async):
//    the next K-tile is fetched into registers while the current one feeds the MMAs.
//  * Smem rows padded 32 -> 40 halves to avoid bank conflicts on ldmatrix-style reads.
//  * Requires K % 8 == 0 and N % 8 == 0 (16-byte vectors); M is arbitrary.
//    Otherwise gemm_tc_launch falls back to gemm_shared.
// ======================================================================================
#include <mma.h>
using namespace nvcuda;

constexpr int TC_BM = 128, TC_BN = 128, TC_BK = 32;
constexpr int TC_LD = TC_BK + 8;          // padded smem row stride (halves), 80 B
constexpr int TC_THREADS = 256;

__global__ void __launch_bounds__(TC_THREADS, 2)
gemm_tc(const half* __restrict__ X, const half* __restrict__ W,
        half* __restrict__ Y, int M, int N, int K) {
    __shared__ __align__(128) half smem[2][2][TC_BM * TC_LD];   // [stage][A/B][row*LD+k], 40 KB

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2;      // 0..1  -> 64 rows each
    const int wn = warp & 3;       // 0..3  -> 32 cols each
    const int bm = blockIdx.y * TC_BM, bn = blockIdx.x * TC_BN;

    // each thread moves 2 uint4 of A and 2 of B per K-tile
    const int lrow = tid >> 2;            // 0..63
    const int lcol = (tid & 3) * 8;       // 0,8,16,24
    uint4 ra[2], rb[2];

    auto gload = [&](int k0) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int r = lrow + j * 64;
            bool kin = (k0 + lcol) < K;
            ra[j] = (kin && bm + r < M) ? *reinterpret_cast<const uint4*>(X + (size_t)(bm + r) * K + k0 + lcol)
                                        : make_uint4(0, 0, 0, 0);
            rb[j] = (kin && bn + r < N) ? *reinterpret_cast<const uint4*>(W + (size_t)(bn + r) * K + k0 + lcol)
                                        : make_uint4(0, 0, 0, 0);
        }
    };
    auto sstore = [&](int s) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int r = lrow + j * 64;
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

void gemm_sharedlaunch(const half* X, const half* Y, half* Y, int M, int N, int K){
    __shared__ __align__ (128) half smem[2][2][TC_BM * TC_LD];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2;      // 0..1  -> 64 rows each
    const int wn = warp & 3;       // 0..3  -> 32 cols each
    const int bm = blockIdx.y * TC_BM, bn = blockIdx.x * TC_BN;

    // each thread moves 2 uint4 of A and 2 of B per K-tile
    const int lrow = tid >> 2;            // 0..63
    const int lcol = (tid & 3) * 8;       // 0,8,16,24
    
    const int tid =threadIdx.x, warp = tid >> 5, lane = tid & 31; 
    const int wm = warp >> 2; 
    const int wn = warp >> 3; 

    const int bm = blockIdx.y * TC_BM, bn = blockIdx.x * TC_BN; 
    const int lrow = tid >> 2; 
    const int lcol = (tid & 3) * 8; 
    uint ra[8], rb[8]; 

}
void gemm_tc_launch(const half* X, const half* W, half* Y, int M, int N, int K) {
    if ((K & 7) || (N & 7)) { gemm_shared_launch(X, W, Y, M, N, K); return; }
    dim3 grid((N + TC_BN - 1) / TC_BN, (M + TC_BM - 1) / TC_BM);
    gemm_tc<<<grid, TC_THREADS, 0, c10::cuda::getCurrentCUDAStream()>>>(X, W, Y, M, N, K);
}

// PyTorch entry: x [..., K] fp16, weight [N, K] fp16  ->  [..., N]   (== x @ weight.T)
torch::Tensor gemm_op(torch::Tensor x, torch::Tensor weight) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kHalf, "x must be fp16 CUDA");
    TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == torch::kHalf && weight.dim() == 2,
                "weight must be 2-D fp16 CUDA");
    TORCH_CHECK(weight.size(1) == x.size(-1), "K mismatch");
    auto x2 = x.contiguous().view({-1, x.size(-1)});
    auto w = weight.contiguous();
    int M = (int)x2.size(0), K = (int)x2.size(1), N = (int)w.size(0);
    auto y = torch::empty({M, N}, x.options());
    gemm_tc_launch(reinterpret_cast<const half*>(x2.data_ptr<at::Half>()),
                   reinterpret_cast<const half*>(w.data_ptr<at::Half>()),
                   reinterpret_cast<half*>(y.data_ptr<at::Half>()), M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    auto sizes = x.sizes().vec();
    sizes.back() = N;
    return y.view(sizes);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("gemm", &gemm_op); }
