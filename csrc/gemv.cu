// Decode GEMV: y[n] = dot(W[n, :], x), the M = 1 case of GEMM.
// x: [..., K] fp16 with exactly one row; W: [N, K] fp16 -> [..., N].
//
// Memory-bound: every weight is read once, so the goal is to stream W at full bandwidth.
// One warp computes one output element; each thread loads 16 bytes (8 halves) at a time,
// so K must be a multiple of 8. fp32 accumulate.
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAStream.h>

constexpr int THREADS = 256;                 // 8 warps = 8 output elements per block
constexpr int WARPS = THREADS / 32;

__global__ void gemv_kernel(const half* __restrict__ x, const half* __restrict__ W,
                            half* __restrict__ y, int N, int K) {
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int n = blockIdx.x * WARPS + warp;       // this warp's output element
    if (n >= N) return;

    const half* wrow = W + (size_t)n * K;
    float acc = 0.0f;
    for (int k = lane * 8; k < K; k += 32 * 8) {
        uint4 wv = *reinterpret_cast<const uint4*>(wrow + k);
        uint4 xv = *reinterpret_cast<const uint4*>(x + k);
        const half2* wp = reinterpret_cast<const half2*>(&wv);
        const half2* xp = reinterpret_cast<const half2*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 a = __half22float2(wp[j]);
            float2 b = __half22float2(xp[j]);
            acc += a.x * b.x + a.y * b.y;
        }
    }

    // sum the 32 partial dot products; lane 0 ends up with the total
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    if (lane == 0) y[n] = __float2half(acc);
}

torch::Tensor gemv(torch::Tensor x, torch::Tensor weight) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kHalf, "x must be fp16 CUDA");
    TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == torch::kHalf && weight.dim() == 2,
                "weight must be 2-D fp16 CUDA");
    int N = (int)weight.size(0), K = (int)weight.size(1);
    TORCH_CHECK(x.size(-1) == K && x.numel() == K, "x must be a single row of length K");
    TORCH_CHECK(K % 8 == 0, "K must be a multiple of 8");

    auto xc = x.contiguous();
    auto w = weight.contiguous();
    const half* xp = reinterpret_cast<const half*>(xc.data_ptr<at::Half>());
    const half* wp = reinterpret_cast<const half*>(w.data_ptr<at::Half>());
    TORCH_CHECK(reinterpret_cast<uintptr_t>(xp) % 16 == 0 && reinterpret_cast<uintptr_t>(wp) % 16 == 0,
                "x and weight must be 16-byte aligned");

    auto sizes = x.sizes().vec();
    sizes.back() = N;
    auto y = torch::empty(sizes, x.options());

    gemv_kernel<<<(N + WARPS - 1) / WARPS, THREADS, 0, c10::cuda::getCurrentCUDAStream()>>>(
        xp, wp, reinterpret_cast<half*>(y.data_ptr<at::Half>()), N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("gemv", &gemv); }
