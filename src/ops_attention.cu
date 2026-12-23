// Qwen3 GQA with FlashAttention-3 and an optional KV cache.
#include "flash_attention.cuh"
#include <cuda_runtime.h>
#include <stdexcept>

namespace tinyllama {
namespace ops {

static void write_cache(const Tensor& src, Tensor& dst, int64_t pos_offset) {
    size_t row = src.dim(2) * src.dim(3) * dtype_size(src.dtype());
    CUDA_CHECK(cudaMemcpy2DAsync(dst.data_ptr<uint8_t>() + pos_offset * row, dst.dim(1) * row,
                                 src.data_ptr<void>(), src.dim(1) * row,
                                 src.dim(1) * row, src.dim(0), cudaMemcpyDeviceToDevice));
}

static Tensor& bf16_buffer(Tensor& buffer, const std::vector<int64_t>& shape) {
    if (buffer.shape() != shape || buffer.dtype() != DType::BFloat16 ||
        buffer.device() != Device::CUDA || !buffer.is_contiguous()) {
        buffer = Tensor(shape, DType::BFloat16);
    }
    return buffer;
}

// ─────────────────────────────────────────────────────────────────────────────
//  mha — Multi-Head Attention with GQA support
// ─────────────────────────────────────────────────────────────────────────────
Tensor mha(const Tensor& x,
           const Tensor& w_q, const Tensor& w_k,
           const Tensor& w_v, const Tensor& w_o,
           int64_t n_heads,
           int64_t n_kv_heads,
           Tensor* kv_cache_k,
           Tensor* kv_cache_v,
           int64_t pos_offset,
           float rope_theta,
           const Tensor* q_norm,
           const Tensor* k_norm,
           float norm_eps,
           AttentionWorkspace* workspace,
           Tensor* projected_out) {
    if (n_kv_heads == 0) n_kv_heads = n_heads;
    if (x.ndim() != 3 || w_q.ndim() != 2 || w_k.ndim() != 2 || w_k.shape() != w_v.shape() ||
        n_heads <= 0 || n_kv_heads <= 0 || n_heads % n_kv_heads || w_q.dim(0) % n_heads)
        throw std::invalid_argument("mha: invalid input or head count");
    const int64_t batch = x.dim(0), seq_len = x.dim(1), head_dim = w_q.dim(0) / n_heads;
    if (head_dim != 128)
        throw std::invalid_argument("mha: FlashAttention-3 requires head_dim=128");
    if (batch <= 0 || seq_len <= 0 || w_k.dim(0) != n_kv_heads * head_dim)
        throw std::invalid_argument("mha: invalid Q/K/V dimensions");
    if (projected_out && (!projected_out->is_contiguous() || projected_out->device() != Device::CUDA ||
        projected_out->dtype() != DType::BFloat16 || w_o.ndim() != 2 ||
        projected_out->shape() != std::vector<int64_t>{batch, seq_len, w_o.dim(0)}))
        throw std::invalid_argument("mha: invalid projection output");

    AttentionWorkspace local;
    auto& scratch = workspace ? *workspace : local;
    auto project = [&](const Tensor& weight, Tensor& buffer, int64_t heads) {
        // Without persistent scratch, only the view should own the projection.
        if (!workspace) return linear(x, weight).view({batch, seq_len, heads, head_dim});
        auto& flat = bf16_buffer(buffer, {batch, seq_len, heads * head_dim});
        linear_into(x, weight, flat);
        return flat.view({batch, seq_len, heads, head_dim});
    };
    Tensor Q = project(w_q, scratch.q, n_heads);
    Tensor K = project(w_k, scratch.k, n_kv_heads);
    Tensor V = project(w_v, scratch.v, n_kv_heads);

    // Qwen3 normalizes each head before RoPE. RMSNorm input/output must not alias.
    auto normalize = [&](Tensor& t, const Tensor* weight, Tensor& buffer) {
        if (!weight || !weight->numel()) return;
        auto& normed = bf16_buffer(buffer, t.shape());
        rms_norm_into(t, *weight, normed, norm_eps);
        t = normed;
    };
    normalize(Q, q_norm, scratch.q_norm);
    normalize(K, k_norm, scratch.k_norm);

    rope_(Q, K, pos_offset, rope_theta);

    if (bool(kv_cache_k) != bool(kv_cache_v) || pos_offset < 0)
        throw std::invalid_argument("mha: invalid KV cache or position");
    int64_t seq_k = seq_len;
    if (kv_cache_k) {
        if (kv_cache_k->ndim() != 4 || kv_cache_k->shape() != kv_cache_v->shape() ||
            kv_cache_k->device() != Device::CUDA || kv_cache_v->device() != Device::CUDA ||
            kv_cache_k->dtype() != DType::BFloat16 || kv_cache_v->dtype() != DType::BFloat16 ||
            !kv_cache_k->is_contiguous() || !kv_cache_v->is_contiguous() ||
            kv_cache_k->dim(0) != batch || kv_cache_k->dim(2) != n_kv_heads ||
            kv_cache_k->dim(3) != head_dim || pos_offset > kv_cache_k->dim(1) - seq_len)
            throw std::invalid_argument("mha: invalid KV cache shape or capacity");
        if (reinterpret_cast<uintptr_t>(kv_cache_k->data_ptr<void>()) % 16 ||
            reinterpret_cast<uintptr_t>(kv_cache_v->data_ptr<void>()) % 16)
            throw std::invalid_argument("mha: FlashAttention-3 requires 16-byte aligned KV cache");
        write_cache(K, *kv_cache_k, pos_offset);
        write_cache(V, *kv_cache_v, pos_offset);
        seq_k += pos_offset;
    }

    // Read only the valid prefix, retaining the batch stride of the cache.
    const Tensor& keys = kv_cache_k ? *kv_cache_k : K;
    const Tensor& values = kv_cache_v ? *kv_cache_v : V;
    flash_attention(Q, keys, values, seq_k, scratch);
    Tensor out_flat = scratch.output.view({batch, seq_len, n_heads * head_dim});

    if (!projected_out) return linear(out_flat, w_o);
    linear_into(out_flat, w_o, *projected_out);
    return *projected_out;
}

}  // namespace ops
}  // namespace tinyllama
