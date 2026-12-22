// BF16 elementwise activations; arithmetic is performed in FP32.
#include "tinyllama/ops.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cassert>
#include <cmath>

namespace tinyllama::ops {

enum class ElementOp { Silu, Mul, Add };

template<ElementOp op>
__global__ void elementwise_kernel(const __nv_bfloat16* a, const __nv_bfloat16* b,
                                   __nv_bfloat16* out, int64_t n) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = float(a[i]);
    if constexpr (op == ElementOp::Silu)
        out[i] = __float2bfloat16(v / (1.f + expf(-v)));
    else if constexpr (op == ElementOp::Mul)
        out[i] = __float2bfloat16(v * float(b[i]));
    else
        out[i] = __float2bfloat16(v + float(b[i]));
}

template<ElementOp op>
static void elementwise_into(const Tensor& a, const Tensor* b, Tensor& out) {
    if (a.shape() != out.shape() || a.dtype() != DType::BFloat16 ||
        out.dtype() != DType::BFloat16 || a.device() != Device::CUDA ||
        out.device() != Device::CUDA || (b && a.shape() != b->shape()))
        throw std::invalid_argument("elementwise: incompatible input or output");
    elementwise_kernel<op><<<(a.numel() + 255) / 256, 256>>>(
        a.data_ptr<__nv_bfloat16>(), b ? b->data_ptr<__nv_bfloat16>() : nullptr,
        out.data_ptr<__nv_bfloat16>(), a.numel());
    CUDA_CHECK(cudaGetLastError());
}

template<ElementOp op>
static Tensor elementwise(const Tensor& a, const Tensor* b = nullptr) {
    Tensor out(a.shape(), DType::BFloat16, Device::CUDA);
    elementwise_into<op>(a, b, out);
    return out;
}

void silu_into(const Tensor& x, Tensor& out) { elementwise_into<ElementOp::Silu>(x, nullptr, out); }
void mul_into(const Tensor& a, const Tensor& b, Tensor& out) {
    elementwise_into<ElementOp::Mul>(a, &b, out);
}
void add_into(const Tensor& a, const Tensor& b, Tensor& out) {
    elementwise_into<ElementOp::Add>(a, &b, out);
}
Tensor silu(const Tensor& x) { return elementwise<ElementOp::Silu>(x); }
Tensor mul(const Tensor& a, const Tensor& b) { return elementwise<ElementOp::Mul>(a, &b); }
Tensor add(const Tensor& a, const Tensor& b) { return elementwise<ElementOp::Add>(a, &b); }

__global__ void embedding_kernel(const __nv_bfloat16* table, const int32_t* ids,
                                 __nv_bfloat16* out, int64_t d_model,
                                 int64_t vocab_size) {
    int64_t token_pos = blockIdx.x;
    int32_t token_id = ids[token_pos];
    assert(token_id >= 0 && token_id < vocab_size);
    for (int d = threadIdx.x; d < d_model; d += blockDim.x)
        out[token_pos * d_model + d] = table[token_id * d_model + d];
}

Tensor embedding(const Tensor& table, const Tensor& ids) {
    assert(table.ndim() == 2);
    if (ids.dtype() != DType::Int32 || ids.device() != Device::CUDA)
        throw std::invalid_argument("embedding: expected Int32 CUDA token ids");
    int64_t d_model = table.dim(1);
    auto shape = ids.shape();
    shape.push_back(d_model);
    Tensor out(shape, DType::BFloat16, Device::CUDA);
    int threads = std::min<int64_t>(d_model, 256);
    embedding_kernel<<<ids.numel(), threads>>>(table.data_ptr<__nv_bfloat16>(),
        ids.data_ptr<int32_t>(), out.data_ptr<__nv_bfloat16>(), d_model, table.dim(0));
    CUDA_CHECK(cudaGetLastError());
    return out;
}

}  // namespace tinyllama::ops
