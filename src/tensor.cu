// tensor.cu — CUDA device memory management helpers
// 这里是唯一直接调用 CUDA runtime API 的地方。
// tensor.h 中声明的函数在此实现，所有 .cu 算子文件共享。

#include "tinyllama/tensor.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>

namespace tinyllama {
namespace {

struct AllocatorState {
    std::once_flag init_once;
    cudaMemPool_t pool = nullptr;
    int device = -1;
};

AllocatorState& allocator_state() {
    static AllocatorState state;
    return state;
}

void init_allocator() {
    auto& state = allocator_state();
    std::call_once(state.init_once, [&state] {
        CUDA_CHECK(cudaGetDevice(&state.device));
        int supported = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported,
                                          state.device));
        if (!supported)
            throw std::runtime_error("CUDA device does not support asynchronous memory pools");
        CUDA_CHECK(cudaDeviceGetDefaultMemPool(&state.pool, state.device));

        // Retain up to 1 GiB of unused blocks across request-step syncs.
        // This configures the retention limit; it does not eagerly allocate memory.
        uint64_t release_threshold = uint64_t{1} << 30;
        CUDA_CHECK(cudaMemPoolSetAttribute(state.pool, cudaMemPoolAttrReleaseThreshold,
                                           &release_threshold));
        std::fprintf(stderr,
                     "[tinyllama] using CUDA async memory pool (release threshold: 1 GiB)\n");
    });
}

void report_async_free_error(cudaError_t status) noexcept {
    if (status != cudaSuccess)
        std::fprintf(stderr, "[tinyllama] cudaFreeAsync failed: %s\n",
                     cudaGetErrorString(status));
}

}  // namespace

std::shared_ptr<void> cuda_alloc(size_t bytes) {
    init_allocator();
    auto& state = allocator_state();
    int current_device = -1;
    CUDA_CHECK(cudaGetDevice(&current_device));
    if (current_device != state.device)
        throw std::runtime_error("CUDA async allocator currently supports one active device");

    void* ptr = nullptr;
    CUDA_CHECK(cudaMallocAsync(&ptr, bytes, nullptr));
    return std::shared_ptr<void>(ptr, [device = state.device](void* p) noexcept {
        if (!p) return;
        int current = -1;
        cudaError_t status = cudaGetDevice(&current);
        if (status != cudaSuccess) {
            report_async_free_error(status);
            return;
        }
        if (current != device) {
            status = cudaSetDevice(device);
            if (status != cudaSuccess) {
                report_async_free_error(status);
                return;
            }
        }
        report_async_free_error(cudaFreeAsync(p, nullptr));
        if (current != device) report_async_free_error(cudaSetDevice(current));
    });
}

void cuda_memset_zero(void* ptr, size_t bytes) {
    CUDA_CHECK(cudaMemset(ptr, 0, bytes));
}

void cuda_memcpy_h2d(void* dst, const void* src, size_t bytes) {
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
}

void cuda_memcpy_d2h(void* dst, const void* src, size_t bytes) {
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}

void cuda_memcpy_d2d(void* dst, const void* src, size_t bytes) {
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice));
}

}  // namespace tinyllama
