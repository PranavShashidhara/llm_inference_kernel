// RMSNorm: out = x * rsqrt(mean(x^2) + eps) * weight, fp32 math, fp16 in/out.
// Matches qwen3_ref.rmsnorm. Called with x = [S, D] (layer norms) and [S, heads, head_dim]
// (QK-norm), so the launcher flattens everything but the last dim into rows.
//
// This file is compiled on demand by python/tinyinfer/models/qwen3_custom.py (build_ops).
// Contract: define a function named like the op ("rmsnorm") and export it with PYBIND11_MODULE.
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAStream.h>

constexpr int THREADS = 256;  // multiple of 32, <= 1024

__global__ void rmsnorm_kernel(const half* __restrict__ x, const half* __restrict__ w,
                               half* __restrict__ out, int D, float eps) {
    const half* xr = x + (size_t)blockIdx.x * D;   // one block per row
    half* outr = out + (size_t)blockIdx.x * D;

    // 1. per-thread partial sum of squares (strided over the row)
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __half2float(xr[i]);
        ss += v * v;
    }

    // 2. block reduce: warp shuffle, then one value per warp through shared memory
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
    __shared__ float warp_sums[THREADS / 32];
    __shared__ float inv_rms;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.f;
        for (int i = 0; i < THREADS / 32; ++i) total += warp_sums[i];
        inv_rms = rsqrtf(total / D + eps);
    }
    __syncthreads();

    // 3. scale and write
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        outr[i] = __float2half(__half2float(xr[i]) * inv_rms * __half2float(w[i]));
}

torch::Tensor rmsnorm(torch::Tensor x, torch::Tensor weight, double eps) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kHalf, "x must be fp16 CUDA");
    TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == torch::kHalf, "weight must be fp16 CUDA");
    TORCH_CHECK(weight.numel() == x.size(-1), "weight size must equal last dim of x");

    auto x2 = x.contiguous().view({-1, x.size(-1)});
    auto w = weight.contiguous();
    auto out = torch::empty_like(x2);
    int rows = (int)x2.size(0), D = (int)x2.size(1);

    rmsnorm_kernel<<<rows, THREADS, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(x2.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(w.data_ptr<at::Half>()),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()), D, (float)eps);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out.view(x.sizes());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("rmsnorm", &rmsnorm); }
