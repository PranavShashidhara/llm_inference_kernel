// SwiGLU: out = silu(gate) * up, where silu(g) = g * sigmoid(g).
// fp32 math, fp16 in/out. gate and up have the same shape.
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAStream.h>

constexpr int THREADS = 256;

// One thread per element.
__global__ void swiglu_kernel(const half* __restrict__ gate, const half* __restrict__ up,
                              half* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = __half2float(gate[i]);
    float silu = g / (1.0f + expf(-g));
    out[i] = __float2half(silu * __half2float(up[i]));
}

torch::Tensor swiglu(torch::Tensor gate, torch::Tensor up) {
    TORCH_CHECK(gate.is_cuda() && gate.scalar_type() == torch::kHalf, "gate must be fp16 CUDA");
    TORCH_CHECK(up.is_cuda() && up.scalar_type() == torch::kHalf, "up must be fp16 CUDA");
    TORCH_CHECK(gate.sizes() == up.sizes(), "gate and up shapes differ");

    auto g = gate.contiguous();
    auto u = up.contiguous();
    auto out = torch::empty_like(g);
    size_t n = (size_t)g.numel();

    swiglu_kernel<<<(n + THREADS - 1) / THREADS, THREADS, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(g.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(u.data_ptr<at::Half>()),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("swiglu", &swiglu); }
