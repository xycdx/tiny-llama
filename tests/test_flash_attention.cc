#include "tinyllama/ops.h"
#include "safetensors.hh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>

using namespace tinyllama;
using namespace tinyllama::ops;

static Tensor random_bf16(std::vector<int64_t> shape, float scale = 1.f) {
    static std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-scale, scale);
    Tensor t(shape, DType::BFloat16, Device::CPU);
    for (int64_t i = 0; i < t.numel(); ++i)
        t.data_ptr<uint16_t>()[i] = safetensors::float_to_bfloat16(dist(rng));
    return t.cuda();
}

static void check_close(const Tensor& result, const Tensor& reference) {
    if (result.shape() != reference.shape() || result.dtype() != DType::BFloat16)
        throw std::runtime_error("FA3 output shape or dtype mismatch");
    auto a = result.cpu(), b = reference.cpu();
    for (int64_t i = 0; i < a.numel(); ++i) {
        float x = safetensors::bfloat16_to_float(a.data_ptr<uint16_t>()[i]);
        float y = safetensors::bfloat16_to_float(b.data_ptr<uint16_t>()[i]);
        if (!(std::abs(x - y) <= 0.01f + 0.02f * std::abs(y)))
            throw std::runtime_error("FA3 mismatch at " + std::to_string(i) + ": " +
                                     std::to_string(x) + " vs " + std::to_string(y));
    }
}

// Slice each batch independently, preserving the original sequence stride.
static Tensor chunk(const Tensor& cpu, int start, int count) {
    const int64_t width = cpu.dim(2);
    Tensor part({cpu.dim(0), count, width}, DType::BFloat16, Device::CPU);
    for (int b = 0; b < cpu.dim(0); ++b) {
        const auto* src = cpu.data_ptr<uint16_t>() + (b * cpu.dim(1) + start) * width;
        std::copy_n(src, count * width, part.data_ptr<uint16_t>() + b * count * width);
    }
    return part.cuda();
}

int main() try {
    int device;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&prop, device) != cudaSuccess)
        throw std::runtime_error("CUDA device unavailable");
    if (prop.major != 9 || prop.minor != 0) {
        std::cout << "[SKIP] FA3 requires SM90\n";
        return 77;
    }

    // Exercise actual MHA dispatch, including cache writes and padded batch strides.
    // Random cache tails make accidental reads past the valid prefix observable.
    constexpr int batch = 2, heads = 8, kv_heads = 2, d = 128, hidden = 256;
    auto wq = random_bf16({heads * d, hidden}, 0.125f);
    auto wk = random_bf16({kv_heads * d, hidden}, 0.125f);
    auto wv = random_bf16({kv_heads * d, hidden}, 0.125f);
    auto wo = random_bf16({hidden, heads * d}, 0.05f);
    auto k = random_bf16({batch, 384, kv_heads, d});
    auto v = random_bf16(k.shape());
    auto q_norm = random_bf16({d});
    auto k_norm = random_bf16({d});
    const std::vector<int> counts{257, 17, 1, 1};
    int total = 0;
    for (int count : counts) total += count;
    auto input = random_bf16({batch, total, hidden});
    auto full = mha(input, wq, wk, wv, wo, heads, kv_heads, nullptr, nullptr, 0,
                    10000.f, &q_norm, &k_norm).cpu();
    auto cpu = input.cpu();
    Tensor projected({batch, 1, hidden}, DType::BFloat16);
    AttentionWorkspace scratch;
    int offset = 0;
    std::vector<const void*> decode_buffers;
    for (int count : counts) {
        auto x = chunk(cpu, offset, count);
        auto result = mha(x, wq, wk, wv, wo, heads, kv_heads, &k, &v, offset,
                          10000.f, &q_norm, &k_norm, 1e-6f, &scratch,
                          count == 1 ? &projected : nullptr);
        auto q = rms_norm(linear(x, wq).view({batch, count, heads, d}), q_norm, 1e-6f);
        auto new_k = rms_norm(linear(x, wk).view({batch, count, kv_heads, d}), k_norm, 1e-6f);
        rope_(q, new_k, offset);
        check_close(scratch.q_norm, q);
        check_close(scratch.k_norm, new_k);
        if (count == 1) {
            if (result.data_ptr<void>() != projected.data_ptr<void>())
                throw std::runtime_error("MHA did not use the caller's projection buffer");
            std::vector<const void*> current;
            for (auto* t : {&scratch.q, &scratch.k, &scratch.v, &scratch.q_norm,
                            &scratch.k_norm, &scratch.output, &scratch.lse}) {
                if (!t->data_ptr<void>()) throw std::runtime_error("missing decode buffer");
                current.push_back(t->data_ptr<void>());
            }
            if (!decode_buffers.empty() && decode_buffers != current)
                throw std::runtime_error("decode workspace was not reused");
            decode_buffers = current;
        }
        check_close(result, chunk(full, offset, count));
        offset += count;
    }
    std::cout << "[PASS] FA3 BF16 GQA prefill, cached chunk and decode\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << '\n';
    return 1;
}
