// Qwen3 GQA with optional KV cache and causal softmax.
#include "tinyllama/ops.h"
#include <cuda_bf16.h>
#include "attention_math.cuh"
#include <algorithm>
#include <cuda_runtime.h>
#include <stdexcept>
#include <cmath>

namespace tinyllama {
namespace ops {

// Copy storage bits without rounding. Input sequence capacity can exceed s
// when reading the valid prefix of a batched KV cache.
// todo: 使用直接支持 [B, S, H, D] 布局的 Flash Attention Kernel，或者重新设计 GEMM 的访存方式，消除显式转置。
template<bool to_head_major>
__global__ void transpose_heads(const __nv_bfloat16* src, __nv_bfloat16* dst,
                                int64_t s, int64_t src_s,
                                int64_t n_heads, int64_t head_dim) {
    int64_t b = blockIdx.z, h = blockIdx.y, p = blockIdx.x;
    for (int64_t d = threadIdx.x; d < head_dim; d += blockDim.x) {
        if constexpr (to_head_major)
            dst[((b * n_heads + h) * s + p) * head_dim + d] =
                src[((b * src_s + p) * n_heads + h) * head_dim + d];
        else
            dst[((b * s + p) * n_heads + h) * head_dim + d] =
                src[((b * n_heads + h) * src_s + p) * head_dim + d];
    }
}

template<bool to_head_major>
static Tensor reorder_heads(const Tensor& t, int64_t s) {
    int64_t batch = t.dim(0), head_dim = t.dim(3);
    int64_t n_heads = t.dim(to_head_major ? 2 : 1);
    int64_t src_s = t.dim(to_head_major ? 1 : 2);
    Tensor out({batch, to_head_major ? n_heads : s, to_head_major ? s : n_heads, head_dim},
               DType::BFloat16, Device::CUDA);
    dim3 grid(s, n_heads, batch);
    int threads = std::min<int64_t>(head_dim, 256);
    transpose_heads<to_head_major><<<grid, threads>>>(
        t.data_ptr<__nv_bfloat16>(), out.data_ptr<__nv_bfloat16>(),
        s, src_s, n_heads, head_dim);
    CUDA_CHECK(cudaGetLastError());
    return out;
}

static void write_cache(const Tensor& src, Tensor& dst, int64_t pos_offset) {
    size_t row = src.dim(2) * src.dim(3) * dtype_size(src.dtype());
    CUDA_CHECK(cudaMemcpy2DAsync(dst.data_ptr<uint8_t>() + pos_offset * row, dst.dim(1) * row,
                                 src.data_ptr<void>(), src.dim(1) * row,
                                 src.dim(1) * row, src.dim(0), cudaMemcpyDeviceToDevice));
}

// GQA-aware attention: causal masking is fused into the FP32 softmax.
static Tensor sdpa_gqa(const Tensor& Q, const Tensor& K, const Tensor& V,
                       int64_t pos_offset) {
    if (K.shape() != V.shape()) throw std::invalid_argument("attention: K/V shape mismatch");
    float scale = 1.0f / sqrtf(float(Q.dim(3)));
    Tensor scores = attention_scores(Q, K, scale);
    Tensor probs = attention_softmax(scores, pos_offset);
    return attention_values(probs, V);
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
           float norm_eps) {
    if (n_kv_heads == 0) n_kv_heads = n_heads;
    if (x.ndim() != 3 || w_q.ndim() != 2 || w_k.ndim() != 2 || w_k.shape() != w_v.shape() ||
        n_heads <= 0 || n_kv_heads <= 0 || n_heads % n_kv_heads || w_q.dim(0) % n_heads)
        throw std::invalid_argument("mha: invalid input or head count");
    const int64_t batch = x.dim(0), seq_len = x.dim(1), head_dim = w_q.dim(0) / n_heads;
    if (head_dim <= 0 || head_dim % 2 || w_k.dim(0) != n_kv_heads * head_dim)
        throw std::invalid_argument("mha: invalid Q/K/V dimensions");

    // ── 1. 线性投影 ───────────────────────────────────────────────────────────
    Tensor Q = linear(x, w_q);   // [batch, seq, n_heads * head_dim]
    Tensor K = linear(x, w_k);   // [batch, seq, n_kv_heads * head_dim]
    Tensor V = linear(x, w_v);   // [batch, seq, n_kv_heads * head_dim]

    // ── 2. reshape → [batch, seq, n_heads/n_kv_heads, head_dim] ──────────────
    Q = Q.view({batch, seq_len, n_heads, head_dim});
    K = K.view({batch, seq_len, n_kv_heads, head_dim});
    V = V.view({batch, seq_len, n_kv_heads, head_dim});

    // ── 3. QK-Norm（Qwen3：在 RoPE 之前对每个 head 的 Q/K 做 RMSNorm）──────────
    //  与 HF `self.q_norm(self.q_proj(x).view(..., head_dim))` 再 apply_rotary 的
    //  顺序一致（权重会破坏旋转对称性，所以 norm 与 RoPE 的先后不能交换）。
    //  Q 为 [batch, seq, n_heads, head_dim]，rms_norm 按最后一维（head_dim）规约。
    if (q_norm && q_norm->numel() > 0) {
        Q = rms_norm(Q, *q_norm, norm_eps);
    }
    if (k_norm && k_norm->numel() > 0) {
        K = rms_norm(K, *k_norm, norm_eps);
    }

    // ── 4. RoPE ───────────────────────────────────────────────────────────────
    rope_(Q, K, pos_offset, rope_theta);

    // ── 5. KV-Cache 写入 ──────────────────────────────────────────────────────
    if (bool(kv_cache_k) != bool(kv_cache_v) || pos_offset < 0)
        throw std::invalid_argument("mha: invalid KV cache or position");
    int64_t seq_k = seq_len;
    if (kv_cache_k) {
        if (kv_cache_k->ndim() != 4 || kv_cache_k->shape() != kv_cache_v->shape() ||
            !kv_cache_k->is_contiguous() || !kv_cache_v->is_contiguous() ||
            kv_cache_k->dim(0) != batch || kv_cache_k->dim(2) != n_kv_heads ||
            kv_cache_k->dim(3) != head_dim || pos_offset > kv_cache_k->dim(1) - seq_len)
            throw std::invalid_argument("mha: invalid KV cache shape or capacity");
        write_cache(K, *kv_cache_k, pos_offset);
        write_cache(V, *kv_cache_v, pos_offset);
        seq_k += pos_offset;
    }

    // Read only the valid prefix, retaining the batch stride of the cache.
    Tensor Qh = reorder_heads<true>(Q, seq_len);
    Tensor Kh = reorder_heads<true>(kv_cache_k ? *kv_cache_k : K, seq_k);
    Tensor Vh = reorder_heads<true>(kv_cache_v ? *kv_cache_v : V, seq_k);

    // ── 8. GQA-aware SDPA; causal masking is fused into softmax ──────────────
    Tensor attn_out = sdpa_gqa(Qh, Kh, Vh, kv_cache_k ? pos_offset : 0);
    // [batch, n_heads, seq_len, head_dim]

    // ── 9. 拼合 heads ────────────────────────────────────────────────────────
    Tensor concat = reorder_heads<false>(attn_out, seq_len);   // [batch, seq, n_heads, head_dim]
    Tensor out_flat = concat.view({batch, seq_len, n_heads * head_dim});

    // ── 10. 输出投影 ─────────────────────────────────────────────────────────
    return linear(out_flat, w_o);
}

}  // namespace ops
}  // namespace tinyllama
