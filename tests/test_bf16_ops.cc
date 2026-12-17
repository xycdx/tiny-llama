// Deterministic tests for the BF16 inference operator path.
#include "tinyllama/ops.h"
#include "safetensors.hh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <iostream>

using namespace tinyllama;
using namespace tinyllama::ops;

static void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

static Tensor make(std::vector<int64_t> shape, const std::vector<float>& values) {
    Tensor cpu(shape, DType::BFloat16, Device::CPU);
    require(cpu.numel() == int64_t(values.size()), "fixture size mismatch");
    for (size_t i = 0; i < values.size(); ++i)
        cpu.data_ptr<uint16_t>()[i] = safetensors::float_to_bfloat16(values[i]);
    return cpu.cuda();
}

static float value(const Tensor& cpu, int64_t i) {
    return safetensors::bfloat16_to_float(cpu.data_ptr<uint16_t>()[i]);
}

static void test_gemm() {
    std::vector<float> lhs(256, 1.f), rhs(256, 1.f);
    rhs[0] = 2.f;
    auto a = make({1, 256}, lhs), b = make({1, 256}, rhs);
    Tensor logits = linear_fp32(a, b);
    require(logits.dtype() == DType::Float32 && logits.cpu().data_ptr<float>()[0] == 257.f,
            "FP32 LM head output and accumulation");
    Tensor y = linear(a, b);
    require(y.dtype() == DType::BFloat16 && value(y.cpu(), 0) == 256.f,
            "BF16 projection output");
}

static void test_elementwise_and_norm() {
    auto x = make({1, 4}, {1.f, 2.f, 3.f, 4.f});
    auto w = make({4}, {1.f, 1.f, 1.f, 1.f});
    auto norm = rms_norm(x, w);
    auto cpu = norm.cpu();
    const float scale = 1.f / std::sqrt(7.5f + 1e-5f);
    for (int i = 0; i < 4; ++i)
        require(std::abs(value(cpu, i) - (i + 1) * scale) < 0.01f, "RMSNorm");
    auto act = mul(silu(x), x).cpu();
    require(std::abs(value(act, 0) - 0.7310586f) < 0.01f, "SiLU and Mul");
    auto sum = add(x, x).cpu();
    require(value(sum, 3) == 8.f, "Add");
}

static void test_attention() {
    // Two batches, each with four Q heads sharing two KV heads. Each head has width 2.
    std::vector<float> identity(8 * 8), select(4 * 8);
    for (int i = 0; i < 8; ++i) identity[i * 8 + i] = 1.f;
    for (int i = 0; i < 4; ++i) select[i * 8 + i] = 1.f;
    auto id = make({8, 8}, identity);
    auto kv = make({4, 8}, select);
    auto table = make({3, 8}, {1,0, 0,1, 1,1, -1,0,
                               0,1, 1,0, 0,1,  1,1,
                               1,1, 0,0, 1,0,  0,1});
    auto tokens = [&](std::vector<int32_t> ids) {
        Tensor cpu({2, int64_t(ids.size() / 2)}, DType::Int32, Device::CPU);
        std::copy(ids.begin(), ids.end(), cpu.data_ptr<int32_t>());
        return embedding(table, cpu.cuda());
    };
    auto x = tokens({0,1,2, 1,2,0});
    auto full = mha(x, id, kv, kv, id, 4, 2).cpu();
    require(full.shape() == x.shape() && full.dtype() == DType::BFloat16,
            "BF16 GQA output shape/dtype");
    // Only token zero is visible in the first row. Its V must repeat per group.
    const float first[2][8] = {{1,0, 1,0, 0,1, 0,1}, {0,1, 0,1, 1,0, 1,0}};
    for (int b = 0; b < 2; ++b)
        for (int d = 0; d < 8; ++d)
            require(value(full, b * 24 + d) == first[b][d], "causal mask or KV head mapping");

    // Capacity exceeds the valid prefix so the second batch uses a padded stride.
    Tensor k({2, 4, 2, 2}, DType::BFloat16), v({2, 4, 2, 2}, DType::BFloat16);
    auto prefix = mha(tokens({0,1, 1,2}), id, kv, kv, id, 4, 2, &k, &v).cpu();
    auto decode = mha(tokens({2,0}), id, kv, kv, id, 4, 2, &k, &v, 2).cpu();
    for (int b = 0; b < 2; ++b) {
        for (int i = 0; i < 24; ++i) {
            float actual = i < 16 ? value(prefix, b * 16 + i) : value(decode, b * 8 + i - 16);
            require(std::abs(actual - value(full, b * 24 + i)) < 0.01f,
                    "cached prefill/decode differs from full attention");
        }
    }
}

int main() try {
    int device = 0;
    cudaDeviceProp prop{};
    require(cudaGetDevice(&device) == cudaSuccess &&
            cudaGetDeviceProperties(&prop, device) == cudaSuccess,
            "CUDA device unavailable");
    if (prop.major < 8) {
        std::cout << "[SKIP] BF16 GEMM requires SM80 or newer\n";
        return 77;
    }
    test_gemm();
    test_elementwise_and_norm();
    test_attention();
    std::cout << "[PASS] BF16 inference operators with FP32 accumulation\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << '\n';
    return 1;
}
