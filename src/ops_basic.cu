// BF16 Qwen3 projections, grouped attention and FP32 reductions.
#include "tinyllama/ops.h"
#include <cuda_bf16.h>
#include "attention_math.cuh"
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
__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int mask = 16; mask > 0; mask >>= 1)
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1)
        val += __shfl_xor_sync(0xffffffff, val, mask);
    return val;
}

// ─────────────────────────────────────────────────────────────────────────────
//  Softmax kernel
//  Grid : (outer,)   Block : row_threads(last_dim)
//  每个 block 处理 x[i, :]，先规约求 max，再求 sum，最后归一化。
// ─────────────────────────────────────────────────────────────────────────────
__global__ void softmax_kernel(const float* x, __nv_bfloat16* out, int64_t last_dim,
                               int64_t seq_q, int64_t pos_offset) {
    extern __shared__ float smem[];   // size = warp_count

    int row   = blockIdx.x;
    int64_t offset = row * last_dim;
    const float* row_ptr = x + offset;
    int64_t query_pos = row % seq_q;
    auto score = [&](int i) {
        return i <= pos_offset + query_pos ? row_ptr[i] : -INFINITY;
    };
    int tid = threadIdx.x;
    int lane = tid % 32;               // warp 内 lane 编号
    int warp = tid / 32;               // warp 编号
    int warp_count = (blockDim.x + 31) / 32;

    // Step 1: parallel max
    // warp 内规约后，每个 warp 把部分结果写入 smem[warp]；
    // 随后所有线程按 lane 读取 smem[lane] 并在各自 warp 内做同样的规约，
    // 从而每个线程都得到全局 max（用 tid 读取只有 warp 0 能拿到正确结果！）。
    float maxval = -INFINITY;
    for (int i = tid; i < last_dim; i += blockDim.x)
        maxval = fmaxf(maxval, score(i));
    maxval = warp_reduce_max(maxval);
    if (lane == 0) smem[warp] = maxval;
    __syncthreads();
    maxval = (lane < warp_count) ? smem[lane] : -INFINITY;
    maxval = warp_reduce_max(maxval);
    __syncthreads();   // 确保所有 warp 读完 smem 后再复用 smem

    // Keep the first exponential in a register. For longer rows, recompute
    // the rest instead of rounding unnormalized probabilities to BF16.
    float first = tid < last_dim ? expf(score(tid) - maxval) : 0.f;
    float sumval = first;
    for (int i = tid + blockDim.x; i < last_dim; i += blockDim.x)
        sumval += expf(score(i) - maxval);
    sumval = warp_reduce_sum(sumval);
    if (lane == 0) smem[warp] = sumval;
    __syncthreads();
    sumval = (lane < warp_count) ? smem[lane] : 0.0f;
    sumval = warp_reduce_sum(sumval);

    float inv = 1.0f / sumval;
    if (tid < last_dim) out[offset + tid] = __float2bfloat16(first * inv);
    for (int i = tid + blockDim.x; i < last_dim; i += blockDim.x)
        out[offset + i] = __float2bfloat16(expf(score(i) - maxval) * inv);
}

// Full warps are required by __shfl_xor_sync even for short, odd-length rows.
// Cap register use per block, especially for BF16 kernels built with -G.
// Every thread handles additional columns at stride blockDim.x.
static int row_threads(int64_t width) {
    return (int)std::min<int64_t>(256, ((width + 31) / 32) * 32);
}

Tensor attention_softmax(const Tensor& scores, int64_t pos_offset) {
    if (scores.ndim() != 4 || scores.numel() == 0 || pos_offset < 0 ||
        pos_offset > scores.dim(-1) - scores.dim(-2))
        throw std::invalid_argument("attention softmax: invalid causal dimensions");
    Tensor probs(scores.shape(), DType::BFloat16, Device::CUDA);
    int64_t width = scores.dim(-1);
    int threads = row_threads(width);
    int smem = (threads / 32) * sizeof(float);
    softmax_kernel<<<scores.numel() / width, threads, smem>>>(
        scores.data_ptr<float>(), probs.data_ptr<__nv_bfloat16>(), width,
        scores.dim(-2), pos_offset);
    CUDA_CHECK(cudaGetLastError());
    return probs;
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

void rms_norm_into(const Tensor& x, const Tensor& weight, Tensor& out, float eps) {
    int64_t hidden = x.dim(-1);
    if (weight.numel() != hidden || x.shape() != out.shape() ||
        x.dtype() != DType::BFloat16 || out.dtype() != DType::BFloat16 ||
        x.device() != Device::CUDA || out.device() != Device::CUDA)
        throw std::invalid_argument("rms_norm: incompatible input, weight, or output");
    int threads = row_threads(hidden);
    int smem = (threads / 32) * sizeof(float);
    rms_norm_kernel<<<x.numel() / hidden, threads, smem>>>(
        x.data_ptr<__nv_bfloat16>(), weight.data_ptr<__nv_bfloat16>(),
        out.data_ptr<__nv_bfloat16>(), hidden, eps);
    CUDA_CHECK(cudaGetLastError());
}

Tensor rms_norm(const Tensor& x, const Tensor& weight, float eps) {
    Tensor out(x.shape(), DType::BFloat16, Device::CUDA);
    rms_norm_into(x, weight, out, eps);
    return out;
}

// ─────────────────────────────────────────────────────────────────────────────
// Row-major C = A @ op(B) is column-major C^T = op(B)^T @ A^T.
// QK^T writes FP32 scores; probabilities @ V writes BF16 activations.
static Tensor grouped_gemm(const Tensor& A, const Tensor& B, bool transpose_b, float scale) {
    if (A.ndim() != 4 || B.ndim() != 4 || A.dim(0) != B.dim(0) ||
        B.dim(1) <= 0 || A.dim(1) % B.dim(1) != 0)
        throw std::invalid_argument("GQA: invalid batch or head count");

    // Consecutive Q heads share one KV head. Fold their rows into a single
    // matrix per (batch, KV head) without copying K/V or changing output layout.
    const int64_t reps = A.dim(1) / B.dim(1);
    const int64_t M = reps * A.dim(2), K = A.dim(3);
    const int64_t N = B.dim(transpose_b ? 2 : 3);
    if (M <= 0 || N <= 0 || K <= 0 || K != B.dim(transpose_b ? 3 : 2))
        throw std::invalid_argument("GQA: invalid matrix dimensions");

    Tensor C({A.dim(0), A.dim(1), A.dim(2), N},
             transpose_b ? DType::Float32 : DType::BFloat16);
    constexpr float beta = 0.f;
    auto status = cublasGemmStridedBatchedEx(
        cublas_handle(), transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N,
        N, M, K, &scale, B.data_ptr<void>(), CUDA_R_16BF, B.dim(3), N * K,
        A.data_ptr<void>(), CUDA_R_16BF, K, M * K,
        &beta, C.data_ptr<void>(), transpose_b ? CUDA_R_32F : CUDA_R_16BF, N, M * N,
        B.dim(0) * B.dim(1), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cublasGemmStridedBatchedEx failed: " + std::to_string(status));
    return C;
}

Tensor attention_scores(const Tensor& Q, const Tensor& K, float scale) {
    return grouped_gemm(Q, K, true, scale);
}

Tensor attention_values(const Tensor& probs, const Tensor& V) {
    return grouped_gemm(probs, V, false, 1.f);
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
