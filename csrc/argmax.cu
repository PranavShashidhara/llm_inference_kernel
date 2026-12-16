// Greedy sampling: index of the largest logit in each row. logits: [..., V] fp16 -> [...] int64.
//
// Each element becomes a 64-bit key, so that one atomicMax finds both the value and its index:
//   high 32 bits: the float's bits, remapped so unsigned order matches numeric order
//   low  32 bits: ~index, so that on a tie the LOWEST index wins (same as torch.argmax)
// NaN logits are not handled.
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAStream.h>

constexpr int THREADS = 256;
constexpr int CHUNK = 4096;   // elements handled by one block

__device__ __forceinline__ unsigned long long make_key(float v, unsigned idx) {
    unsigned u = __float_as_uint(v + 0.0f);          // + 0.0f turns -0 into +0
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);  // negatives below positives
    return ((unsigned long long)u << 32) | (0xFFFFFFFFu - idx);
}

// Grid: x = chunk of a row, y = row. best[row] must start at 0.
__global__ void argmax_kernel(const half* __restrict__ x, unsigned long long* __restrict__ best, int V) {
    const half* row = x + (size_t)blockIdx.y * V;
    int start = blockIdx.x * CHUNK;
    int end = min(start + CHUNK, V);

    // 1. each thread finds the best key among its own elements
    unsigned long long mine = 0;
    for (int i = start + threadIdx.x; i < end; i += blockDim.x)
        mine = max(mine, make_key(__half2float(row[i]), i));

    // 2. reduce within the block, then one atomic per block to global memory
    __shared__ unsigned long long block_best;
    if (threadIdx.x == 0) block_best = 0;
    __syncthreads();
    atomicMax(&block_best, mine);
    __syncthreads();
    if (threadIdx.x == 0) atomicMax(&best[blockIdx.y], block_best);
}

torch::Tensor argmax(torch::Tensor logits) {
    TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == torch::kHalf, "logits must be fp16 CUDA");
    auto x = logits.contiguous().view({-1, logits.size(-1)});
    int rows = (int)x.size(0), V = (int)x.size(1);
    TORCH_CHECK(rows > 0 && rows <= 65535 && V > 0, "unsupported shape");

    auto best = torch::zeros({rows}, x.options().dtype(torch::kLong));
    dim3 grid((V + CHUNK - 1) / CHUNK, rows);
    argmax_kernel<<<grid, THREADS, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<unsigned long long*>(best.data_ptr<int64_t>()), V);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // low 32 bits hold 0xFFFFFFFF - index
    auto idx = 0xFFFFFFFFLL - best.bitwise_and(0xFFFFFFFFLL);
    auto sizes = logits.sizes().vec();
    sizes.pop_back();
    return idx.view(sizes);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("argmax", &argmax); }
