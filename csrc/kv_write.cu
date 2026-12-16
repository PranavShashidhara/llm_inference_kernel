// KV-cache write: copy the new tokens' K (or V) into a preallocated cache, in place:
//   cache[pos : pos+S] = new
// cache: [max_len, kv_heads, head_dim] fp16; new: [S, kv_heads, head_dim] fp16.
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAStream.h>

constexpr int THREADS = 256;

// One thread copies one element.
__global__ void kv_write_kernel(const half* __restrict__ src, half* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = src[i];
}

void kv_write(torch::Tensor cache, torch::Tensor new_kv, int64_t pos) {
    TORCH_CHECK(cache.is_cuda() && cache.scalar_type() == torch::kHalf && cache.is_contiguous(),
                "cache must be contiguous fp16 CUDA (it is written in place)");
    TORCH_CHECK(new_kv.is_cuda() && new_kv.scalar_type() == torch::kHalf, "new must be fp16 CUDA");
    TORCH_CHECK(cache.dim() == 3 && new_kv.dim() == 3 && cache.size(1) == new_kv.size(1) &&
                cache.size(2) == new_kv.size(2), "cache and new must share [kv_heads, head_dim]");
    TORCH_CHECK(pos >= 0 && pos + new_kv.size(0) <= cache.size(0), "write runs past the end of the cache");

    auto src = new_kv.contiguous();
    size_t n = (size_t)src.numel();
    if (n == 0) return;
    size_t row = (size_t)cache.size(1) * cache.size(2);   // halves per token

    kv_write_kernel<<<(n + THREADS - 1) / THREADS, THREADS, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(src.data_ptr<at::Half>()),
        reinterpret_cast<half*>(cache.data_ptr<at::Half>()) + (size_t)pos * row, n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("kv_write", &kv_write); }
