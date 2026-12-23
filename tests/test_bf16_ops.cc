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

static void check_rms_norm(int rows, int width, bool offset_weight = false) {
    // Exactly representable BF16 data; vary the scale by row and exercise eps.
    constexpr float eps = 1e-6f;
    std::vector<float> inputs(rows * width), weights(width + int(offset_weight));
    for (int j = 0; j < width; ++j)
        weights[j + int(offset_weight)] = ((j * 7) % 29 - 14) / 16.f;
    for (int r = 0; r < rows; ++r) {
        float factor = r == 1 ? 0.f : (r == 2 ? 1.f / 32768 : (r + 1) / 32.f);
        for (int j = 0; j < width; ++j)
            inputs[r * width + j] = ((j * 13 + r) % 61 - 30) * factor;
    }
    auto x = make({1, rows, width}, inputs);
    auto storage = make({int64_t(weights.size())}, weights);
    // A contiguous BF16 weight can be misaligned for a 16-byte vector load.
    Tensor w(storage.data_ptr<uint16_t>() + int(offset_weight), {width}, {1},
             DType::BFloat16, Device::CUDA);
    Tensor out(x.shape(), DType::BFloat16);
    rms_norm_into(x, w, out, eps);
    auto actual = out.cpu();
    for (int r = 0; r < rows; ++r) {
        double ss = 0.;
        for (int j = 0; j < width; ++j) {
            double v = inputs[r * width + j];
            ss += v * v;
        }
        double scale = 1. / std::sqrt(ss / width + eps);
        for (int j = 0; j < width; ++j) {
            int i = r * width + j;
            double expected = inputs[i] * scale * weights[j + int(offset_weight)];
            require(std::abs(value(actual, i) - expected) <= 1e-6 + 0.004 * std::abs(expected),
                    "RMSNorm differs from CPU reference");
        }
    }
}

static void test_attention() {
    // Two one-hot tokens. K[0] is zero; Q[1] and K[1] have dot product 8
    // even after RoPE, so the second row has a known non-uniform softmax.
    constexpr int d = 128, h = 4, kv = 2, width = 8;
    std::vector<float> input(2 * width), q(h * d * width), k(kv * d * width),
                       v(kv * d * width), o(width * h * d);
    input[0] = input[width + 1] = 1.f;
    for (int i = 0; i < h; ++i) {
        q[i * d * width + 1] = 2.f;
        o[i * h * d + i * d] = 1.f;
    }
    for (int i = 0; i < kv; ++i) {
        k[i * d * width + 1] = 4.f;
        v[i * d * width] = i + 1.f;
        v[i * d * width + 1] = -(i + 1.f);
    }
    Tensor ids({1, 2}, DType::Int32, Device::CPU);
    ids.data_ptr<int32_t>()[1] = 1;
    auto x = embedding(make({2, width}, input), ids.cuda());
    auto wq = make({h * d, width}, q), wk = make({kv * d, width}, k);
    auto wv = make({kv * d, width}, v), wo = make({width, h * d}, o);
    // Doubling the head counts gives valid GQA shapes but an unsupported width of 64.
    bool rejected = false;
    try {
        mha(x, wq, wk, wv, wo, 2 * h, 2 * kv);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected, "FA3 must reject head_dim=64");
    AttentionWorkspace scratch;
    auto out = mha(x, wq, wk, wv, wo, h, kv, nullptr, nullptr, 0, 10000.f,
                   nullptr, nullptr, 1e-6f, &scratch).cpu();
    require(!scratch.q_norm.numel() && !scratch.k_norm.numel(), "unused QK norm buffers");
    const float p = 1.f / (1.f + std::exp(-8.f / std::sqrt(float(d))));
    for (int i = 0; i < h; ++i) {
        const float first = 1.f + i / 2;
        require(value(out, i) == first, "causal mask or KV head mapping");
        require(std::abs(value(out, width + i) - first * (1.f - 2.f * p)) < 0.01f,
                "FA3 scale or attention weights");
    }
}

int main() try {
    int device = 0;
    cudaDeviceProp prop{};
    require(cudaGetDevice(&device) == cudaSuccess &&
            cudaGetDeviceProperties(&prop, device) == cudaSuccess,
            "CUDA device unavailable");
    if (prop.major != 9 || prop.minor != 0) {
        std::cout << "[SKIP] FA3 requires SM90\n";
        return 77;
    }
    test_gemm();
    test_elementwise_and_norm();
    check_rms_norm(8, 128);
    check_rms_norm(1, 4096);
    check_rms_norm(1, 4096, true);
    check_rms_norm(3, 4096);
    test_attention();
    std::cout << "[PASS] BF16 inference operators with FP32 accumulation\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << '\n';
    return 1;
}
