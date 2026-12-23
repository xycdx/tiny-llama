#include "flash_attention.cuh"
#include <cmath>

// Upstream's default checks call exit(1). Surface launch failures through the
// same exception path as the other ops, including when running the HTTP server.
#include "cuda_check.h"
#undef CHECK_CUDA
#undef CHECK_CUTLASS
#define CHECK_CUDA(call) CUDA_CHECK(call)
#define CHECK_CUTLASS(call) do {                                      \
    const auto status = (call);                                      \
    if (status != cutlass::Status::kSuccess)                          \
        throw std::runtime_error(std::string("FA3: ") +              \
                                 cutlass::cutlassGetStatusString(status)); \
} while (0)
#include "flash_fwd_launch_template.h"

namespace tinyllama::ops {

// Like the tensor pool, the engine uses one active CUDA device.
static int hopper_sm_count() {
    static const int count = [] {
        int device;
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
        if (prop.major != 9 || prop.minor != 0)
            throw std::runtime_error("FlashAttention-3 requires an SM90 GPU (H800/H100)");
        return prop.multiProcessorCount;
    }();
    return count;
}

void flash_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                     int64_t valid_k, AttentionWorkspace& scratch) {
    if (scratch.output.shape() != q.shape() || scratch.output.dtype() != DType::BFloat16 ||
        scratch.output.device() != Device::CUDA || !scratch.output.is_contiguous() ||
        scratch.lse.numel() != q.numel() / 128 || scratch.lse.dtype() != DType::Float32 ||
        scratch.lse.device() != Device::CUDA || !scratch.lse.is_contiguous()) {
        scratch.output = Tensor(q.shape(), DType::BFloat16);
        scratch.lse = Tensor({q.dim(0), q.dim(2), q.dim(1)}, DType::Float32);
    }

    Flash_fwd_params p{};
    p.arch = 90;
    p.num_sm = hopper_sm_count();
    p.is_bf16 = true;
    p.b = p.b_k = q.dim(0);
    p.h = q.dim(2);
    p.h_k = k.dim(2);
    p.d = p.dv = p.d_rounded = p.dv_rounded = 128;
    p.seqlen_q = q.dim(1);
    p.seqlen_k = valid_k;
    p.scale_softmax = 1.0f / sqrtf(float(p.d));
    p.num_splits = 1;

    p.q_ptr = const_cast<void*>(q.data_ptr<void>());
    p.k_ptr = const_cast<void*>(k.data_ptr<void>());
    p.v_ptr = const_cast<void*>(v.data_ptr<void>());
    p.o_ptr = scratch.output.data_ptr<void>();
    p.softmax_lse_ptr = scratch.lse.data_ptr<void>();
    p.q_batch_stride = p.o_batch_stride = q.strides()[0];
    p.q_row_stride = p.o_row_stride = q.strides()[1];
    p.q_head_stride = p.o_head_stride = q.strides()[2];
    // K/V stride uses the physical cache capacity, not the valid prefix.
    p.k_batch_stride = p.v_batch_stride = k.strides()[0];
    p.k_row_stride = p.v_row_stride = k.strides()[1];
    p.k_head_stride = p.v_head_stride = k.strides()[2];
    p.v_dim_stride = 1;

    // FA3 aligns causal masks at the bottom right. A single query sees all
    // valid keys, so it can use the static scheduler without a semaphore.
    p.is_causal = p.seqlen_q > 1;
    p.window_size_left = p.seqlen_k - 1;
    p.window_size_right = 0;
    Tensor counter;
    if (p.is_causal) {
        counter = Tensor({1}, DType::Int32);  // zeroed for each dynamic launch
        p.tile_count_semaphore = counter.data_ptr<int>();
    }

    // Instantiate only dense, non-split BF16 forward, with and without PackGQA.
    p.pack_gqa = p.seqlen_q == 1 && p.h > p.h_k;
    if (p.pack_gqa)
        run_mha_fwd_<90, cutlass::bfloat16_t, 128, 128, false, false, false, true>(p, nullptr);
    else
        run_mha_fwd_<90, cutlass::bfloat16_t, 128, 128, false, false, false, false>(p, nullptr);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace tinyllama::ops
