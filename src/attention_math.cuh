#pragma once

#include "tinyllama/tensor.h"

namespace tinyllama::ops {

Tensor attention_scores(const Tensor& Q, const Tensor& K, float scale);
Tensor attention_values(const Tensor& probs, const Tensor& V);
Tensor attention_softmax(const Tensor& scores, int64_t pos_offset);

}  // namespace tinyllama::ops
