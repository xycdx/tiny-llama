#pragma once

#include "tensor.h"

namespace tinyllama::ops {

// Inputs are contiguous CUDA tensors with BF16 weights and activations. Reductions and GEMMs
// accumulate in FP32; LM-head logits are FP32.
void rms_norm_into(const Tensor& x, const Tensor& weight, Tensor& out, float eps = 1e-5f);
Tensor rms_norm(const Tensor& x, const Tensor& weight, float eps = 1e-5f);
void rope_(Tensor& q, Tensor& k, int64_t pos_offset = 0,
           float theta = 10000.0f);
void linear_into(const Tensor& x, const Tensor& weight, Tensor& out);
Tensor linear(const Tensor& x, const Tensor& weight);
Tensor linear_fp32(const Tensor& x, const Tensor& weight);

// Reused by serialized attention calls. The projected MHA result does not alias it.
struct AttentionWorkspace {
    Tensor q, k, v;
    Tensor q_norm, k_norm;
    Tensor output;
    Tensor lse;
};

// FA3 on SM90: x [batch, seq, hidden], optional 16-byte aligned KV cache.
// K/V buffers have shape [batch, capacity, kv_heads, 128].
// If supplied, projected_out receives the final projection and aliases the return value.
Tensor mha(const Tensor& x,
           const Tensor& w_q, const Tensor& w_k,
           const Tensor& w_v, const Tensor& w_o,
           int64_t n_heads,
           int64_t n_kv_heads = 0,
           Tensor* kv_cache_k = nullptr,
           Tensor* kv_cache_v = nullptr,
           int64_t pos_offset = 0,
           float rope_theta = 10000.0f,
           const Tensor* q_norm = nullptr,
           const Tensor* k_norm = nullptr,
           float norm_eps = 1e-6f,
           AttentionWorkspace* workspace = nullptr,
           Tensor* projected_out = nullptr);
void silu_into(const Tensor& x, Tensor& out);
void mul_into(const Tensor& a, const Tensor& b, Tensor& out);
void add_into(const Tensor& a, const Tensor& b, Tensor& out);
Tensor silu(const Tensor& x);
Tensor mul(const Tensor& a, const Tensor& b);
Tensor add(const Tensor& a, const Tensor& b);
// Token IDs are Int32.
Tensor embedding(const Tensor& table, const Tensor& ids);

}  // namespace tinyllama::ops
