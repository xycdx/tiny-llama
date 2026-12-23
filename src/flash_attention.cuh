#pragma once

#include "tinyllama/ops.h"

namespace tinyllama::ops {

// Dense BSHD inputs, with valid_k rows per batch in the K/V buffers.
void flash_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                     int64_t valid_k, AttentionWorkspace& scratch);

}  // namespace tinyllama::ops
