// RoPE, rotate-half layout. x = [x1 | x2] along head_dim:
//   out1 = x1 * cos - x2 * sin
//   out2 = x2 * cos + x1 * sin
// fp32 math, fp16 in/out. Matches qwen3_ref.apply_rope.
// x: [S, heads, head_dim] fp16; cos, sin: [S, head_dim/2] fp32.
#include <torch/extension.h>
#include <cuda_fp16.h> 
#include <c10/cuda/CUDAStream.h>

constexpr int THREADS = 256;

__global__ void rope_kernel(const half* __restrict__ x, const float* __restrict__ cos_t, const float* __restrict__ sin_t, half* __restrict__ out, int total, int num_heads, int half_dim){
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int i = idx % half_dim; // frequency index
    int row = idx / half_dim; // (token, head)
    int p = row / num_heads; // token index (the cos/sin row already encodes its position)

    size_t i0 = (size_t)row * 2 * half_dim + i;
    size_t i1 =  i0 + half_dim;

    float x0 = __half2float(x[i0]);
    float x1 = __half2float(x[i1]);

    float c = cos_t[(size_t)p * half_dim + i]; // cos(position * theta_i)
    float s = sin_t[(size_t)p * half_dim + i]; // sin(position * theta_i)

    out[i0] = __float2half(x0*c-x1*s); 
    out[i1] = __float2half(x0*s+x1*c); 

}


torch::Tensor rope(torch::Tensor x, torch::Tensor cos, torch::Tensor sin) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kHalf && x.dim() == 3,
                "x must be 3-D fp16 CUDA");
    TORCH_CHECK(cos.is_cuda() && cos.scalar_type() == torch::kFloat, "cos must be fp32 CUDA");
    TORCH_CHECK(sin.is_cuda() && sin.scalar_type() == torch::kFloat, "sin must be fp32 CUDA");
    int S = (int)x.size(0), heads = (int)x.size(1), D = (int)x.size(2);
    TORCH_CHECK(D % 2 == 0, "head_dim must be even");
    TORCH_CHECK(cos.dim() == 2 && cos.size(0) == S && cos.size(1) == D / 2, "cos must be [S, head_dim/2]");
    TORCH_CHECK(sin.sizes() == cos.sizes(), "sin and cos shapes differ");

    auto x2 = x.contiguous();
    auto c = cos.contiguous();
    auto s = sin.contiguous();
    auto out = torch::empty_like(x2);
    int total = S * heads * (D / 2);

    rope_kernel<<<(total + THREADS - 1) / THREADS, THREADS, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(x2.data_ptr<at::Half>()),
        c.data_ptr<float>(), s.data_ptr<float>(),
        reinterpret_cast<half*>(out.data_ptr<at::Half>()), total, heads, D / 2);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("rope", &rope); }
