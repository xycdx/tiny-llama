// BF16 Qwen3 projections and RMSNorm with FP32 accumulation.
#include "tinyllama/ops.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <stdexcept>
#include <cmath>

namespace tinyllama {
namespace ops {

// ─────────────────────────────────────────────────────────────────────────────
//  cuBLAS handle（进程内单例）
// ─────────────────────────────────────────────────────────────────────────────
static cublasHandle_t cublas_handle() {
    static cublasHandle_t handle = [] {
        cublasHandle_t h;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cublasCreate failed");
        // Disable reduced-precision reductions where this math mode is exposed
        // (CUDA 11+). Input conversion and Tensor Core multiplication remain BF16.
#if defined(CUBLAS_VERSION) && CUBLAS_VERSION >= 11000
        if (cublasSetMathMode(h, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)
            != CUBLAS_STATUS_SUCCESS) {
            cublasDestroy(h);
            throw std::runtime_error("failed to set FP32 reduction mode");
        }
#endif
        return h;
    }();
    return handle;
}

// ─────────────────────────────────────────────────────────────────────────────
//  Warp-level reduce helpers
// ─────────────────────────────────────────────────────────────────────────────
__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1)
        val += __shfl_xor_sync(0xffffffff, val, mask);
    return val;
}

// Full warps are required by __shfl_xor_sync even for short, odd-length rows.
// Cap register use per block, especially for BF16 kernels built with -G.
// Every thread handles additional columns at stride blockDim.x.
static int row_threads(int64_t width) {
    return (int)std::min<int64_t>(256, ((width + 31) / 32) * 32);
}

// ─────────────────────────────────────────────────────────────────────────────
//  RMS Norm kernel
//  Grid: (outer,)  Block: row_threads(hidden)
// ─────────────────────────────────────────────────────────────────────────────
__global__ void rms_norm_kernel(const __nv_bfloat16* __restrict__ x,
                                 const __nv_bfloat16* __restrict__ w,
                                 __nv_bfloat16* __restrict__ out,
                                 int64_t hidden, float eps) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid % 32;
    int warp = tid / 32;
    int warp_count = (blockDim.x + 31) / 32;
    const __nv_bfloat16* row_in  = x   + row * hidden;
    __nv_bfloat16*       row_out = out + row * hidden;

    // sum of squares
    float ss = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x)
        ss += float(row_in[i]) * float(row_in[i]);
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    // 每个 warp 内用 lane 读取全部部分和并规约 → 所有线程拿到全局 sum
    ss = (lane < warp_count) ? smem[lane] : 0.0f;
    ss = warp_reduce_sum(ss);

    float scale = rsqrtf(ss / (float)hidden + eps);
    for (int i = tid; i < hidden; i += blockDim.x)
        row_out[i] = __float2bfloat16(float(row_in[i]) * scale * float(w[i]));
}

// One warp owns one Q/K head. Each load spans consecutive lanes.
__global__ void rms_norm_warp_128(const __nv_bfloat16* __restrict__ x,
                                  const __nv_bfloat16* __restrict__ w,
                                  __nv_bfloat16* __restrict__ out, float eps) {
    const int lane = threadIdx.x;
    const int64_t base = int64_t(blockIdx.x) * 128;
    float values[4];
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        values[i] = float(x[base + lane + 32 * i]);
        ss += values[i] * values[i];
    }
    const float scale = rsqrtf(warp_reduce_sum(ss) / 128.f + eps);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int col = lane + 32 * i;
        out[base + col] = __float2bfloat16(values[i] * scale * float(w[col]));
    }
}

struct alignas(16) BF16x8 {
    __nv_bfloat16 v[8];
};
static_assert(sizeof(BF16x8) == 16);

// One decode row: 256 threads, two aligned 128-bit packs per thread.
constexpr int kNormThreads = 256;
__global__ void rms_norm_decode_4096(const BF16x8* __restrict__ x,
                                     const BF16x8* __restrict__ w,
                                     BF16x8* __restrict__ out, float eps) {
    __shared__ float partial[kNormThreads / 32];
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    float values[2][8];
    float sums[2] = {};
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const BF16x8 input = x[tid + i * kNormThreads];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float f = float(input.v[j]);
            values[i][j] = f;
            sums[i] += f * f;
        }
    }
    float ss = warp_reduce_sum(sums[0] + sums[1]);
    if (lane == 0) partial[tid / 32] = ss;
    __syncthreads();
    ss = warp_reduce_sum(lane < kNormThreads / 32 ? partial[lane] : 0.f);
    const float scale = rsqrtf(ss / 4096.f + eps);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int index = tid + i * kNormThreads;
        const BF16x8 weight = w[index];
        BF16x8 result;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            result.v[j] = __float2bfloat16(values[i][j] * scale * float(weight.v[j]));
        out[index] = result;
    }
}

void rms_norm_into(const Tensor& x, const Tensor& weight, Tensor& out, float eps) {
    if (x.numel() <= 0 || weight.numel() != x.dim(-1) || x.shape() != out.shape() ||
        x.dtype() != DType::BFloat16 || weight.dtype() != DType::BFloat16 || out.dtype() != DType::BFloat16 ||
        x.device() != Device::CUDA || weight.device() != Device::CUDA || out.device() != Device::CUDA ||
        !x.is_contiguous() || !weight.is_contiguous() || !out.is_contiguous())
        throw std::invalid_argument("rms_norm: incompatible input, weight, or output");
    const int64_t hidden = x.dim(-1), rows = x.numel() / hidden;
    const auto* input = x.data_ptr<__nv_bfloat16>();
    const auto* w = weight.data_ptr<__nv_bfloat16>();
    auto* output = out.data_ptr<__nv_bfloat16>();
    const auto aligned = [](const void* p) { return reinterpret_cast<uintptr_t>(p) % alignof(BF16x8) == 0; };
    if (hidden == 128) {
        rms_norm_warp_128<<<rows, 32>>>(input, w, output, eps);
    } else if (hidden == 4096 && rows == 1 && aligned(input) && aligned(w) && aligned(output)) {
        rms_norm_decode_4096<<<1, kNormThreads>>>(x.data_ptr<BF16x8>(), weight.data_ptr<BF16x8>(),
                                                 out.data_ptr<BF16x8>(), eps);
    } else {
        int threads = row_threads(hidden);
        int smem = (threads / 32) * sizeof(float);
        rms_norm_kernel<<<rows, threads, smem>>>(input, w, output, hidden, eps);
    }
    CUDA_CHECK(cudaGetLastError());
}

Tensor rms_norm(const Tensor& x, const Tensor& weight, float eps) {
    Tensor out(x.shape(), DType::BFloat16, Device::CUDA);
    rms_norm_into(x, weight, out, eps);
    return out;
}

static void project_into(const Tensor& x, const Tensor& weight, Tensor& out, DType output) {
    if (weight.ndim() != 2 || x.ndim() < 1 || x.dim(-1) <= 0 || x.dim(-1) != weight.dim(1))
        throw std::invalid_argument("linear: input dimension mismatch");
    const int64_t K = x.dim(-1), M = x.numel() / K, N = weight.dim(0);
    auto shape = x.shape();
    shape.back() = N;
    if (out.shape() != shape || out.dtype() != output || out.device() != Device::CUDA)
        throw std::invalid_argument("linear: incompatible output tensor");
    constexpr float alpha = 1.f, beta = 0.f;
    auto status = cublasGemmEx(cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
        weight.data_ptr<void>(), CUDA_R_16BF, K, x.data_ptr<void>(), CUDA_R_16BF, K,
        &beta, out.data_ptr<void>(), output == DType::Float32 ? CUDA_R_32F : CUDA_R_16BF,
        N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cublasGemmEx failed: " + std::to_string(status));
}

static Tensor project(const Tensor& x, const Tensor& weight, DType output) {
    auto shape = x.shape();
    shape.back() = weight.dim(0);
    Tensor out(shape, output);
    project_into(x, weight, out, output);
    return out;
}

void linear_into(const Tensor& x, const Tensor& weight, Tensor& out) {
    project_into(x, weight, out, DType::BFloat16);
}

Tensor linear_fp32(const Tensor& x, const Tensor& weight) {
    return project(x, weight, DType::Float32);
}

Tensor linear(const Tensor& x, const Tensor& weight) {
    return project(x, weight, DType::BFloat16);
}

}  // namespace ops
}  // namespace tinyllama
