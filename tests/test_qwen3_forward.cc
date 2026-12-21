// tests/test_qwen3_forward.cc — 测试 Qwen3Model 的前向传播
//
// 运行：./tests/test_qwen3_forward <model_path> [config_path]

#include "tinyllama/qwen3_model.h"
#include "test_utils.h"
#include <iostream>
#include <iomanip>
#include <cmath>
#include <stdexcept>

using namespace tinyllama;

int main(int argc, char** argv) {
    testutil::ModelArgs args;
    if (!testutil::parse_model_args(argc, argv, args)) return 1;

    std::cout << "=== Qwen3Model Forward Pass Test ===\n\n";

    try {
        std::cout << "Loading model from: " << args.model_path << "\n";
        Qwen3Model model = args.config_path.empty()
            ? Qwen3Model(args.model_path)
            : Qwen3Model(args.model_path, args.config_path);
        std::cout << "✓ Model loaded\n\n";

        // 打印配置
        const auto& cfg = model.config();
        std::cout << "Model Configuration:\n";
        std::cout << "  vocab_size: " << cfg.vocab_size << "\n";
        std::cout << "  hidden_size: " << cfg.hidden_size << "\n";
        std::cout << "  num_hidden_layers: " << cfg.num_hidden_layers << "\n";
        std::cout << "  num_attention_heads: " << cfg.num_attention_heads << "\n";
        std::cout << "  num_key_value_heads: " << cfg.num_key_value_heads << " (GQA)\n";
        std::cout << "  head_dim: " << cfg.head_dim << "\n\n";

        // 将模型移到 CUDA
        std::cout << "Moving model to CUDA...\n";
        model.to_cuda();
        std::cout << "✓ Model on CUDA\n\n";

        // 创建测试输入：[batch=1, seq_len=4]
        std::cout << "Creating test input...\n";
        int batch = 1;
        int seq_len = 4;

        Tensor input_ids({batch, seq_len}, DType::Int32, Device::CPU);
        int32_t* ids_ptr = input_ids.data_ptr<int32_t>();
        // 简单的测试 token IDs
        ids_ptr[0] = 1;
        ids_ptr[1] = 2;
        ids_ptr[2] = 3;
        ids_ptr[3] = 4;

        // 移到 CUDA
        Tensor input_ids_cuda = input_ids.cuda();
        std::cout << "  Input shape: [" << batch << ", " << seq_len << "]\n";
        std::cout << "  Input IDs: [1, 2, 3, 4]\n\n";

        // 前向传播
        std::cout << "Running forward pass...\n";
        Tensor logits = model.forward(input_ids_cuda);
        std::cout << "✓ Forward pass completed\n\n";

        // 检查输出形状
        std::cout << "Output shape: [";
        for (int i = 0; i < logits.ndim(); ++i) {
            if (i > 0) std::cout << ", ";
            std::cout << logits.dim(i);
        }
        std::cout << "]\n";

        if (logits.shape() != std::vector<int64_t>{1, 1, cfg.vocab_size}) {
            std::cerr << "[FAIL] Expected [1, 1, " << cfg.vocab_size << "] logits\n";
            return 1;
        }
        std::cout << "✓ Output shape correct: [1, 1, vocab_size]\n\n";

        // 将 logits 拷贝回 CPU 查看一些值
        Tensor logits_cpu = logits.cpu();
        if (logits_cpu.dtype() != DType::Float32) {
            std::cerr << "[FAIL] Expected FP32 logits, got "
                      << testutil::dtype_name(logits_cpu.dtype()) << "\n";
            return 1;
        }
        const float* logits_ptr = logits_cpu.data_ptr<float>();

        std::cout << "Sample logits (first 10 vocabulary entries):\n";
        for (int i = 0; i < 10; ++i) {
            std::cout << "  vocab[" << i << "]: "
                      << std::fixed << std::setprecision(4)
                      << logits_ptr[i] << "\n";
        }
        std::cout << "\n";

        // 检查是否有 NaN 或 Inf
        bool has_nan = false;
        bool has_inf = false;
        size_t total = logits_cpu.numel();
        for (size_t i = 0; i < total; ++i) {
            float v = logits_ptr[i];
            if (v != v) has_nan = true;  // NaN check
            if (v == INFINITY || v == -INFINITY) has_inf = true;
        }

        if (has_nan) {
            std::cerr << "[FAIL] Output contains NaN values!\n";
            return 1;
        }
        if (has_inf) {
            std::cerr << "[FAIL] Output contains Inf values!\n";
            return 1;
        }

        std::cout << "✓ No NaN or Inf in output\n";

        // Test the cache with a two-token prefill and two single-token appends.
        Qwen3KVCache cache(cfg, seq_len);
        const auto upload = [&](int offset, int count) {
            Tensor input({1, count}, DType::Int32, Device::CUDA);
            input.copy_from_cpu(ids_ptr + offset, count * sizeof(int32_t));
            return input;
        };
        const auto check_cached_logits = [&](int offset, int count, const Tensor& expected) {
            Tensor actual = model.forward(upload(offset, count), &cache).cpu();
            if (cache.length() != offset + count || actual.shape() != expected.shape() ||
                actual.dtype() != DType::Float32)
                throw std::runtime_error("invalid KV cache length or logits shape/dtype");
            const auto* a = actual.data_ptr<float>();
            const auto* e = expected.data_ptr<float>();
            for (int64_t i = 0; i < actual.numel(); ++i) {
                // Chunking can change BF16 rounding due to different GEMM shapes.
                if (!std::isfinite(a[i]) || !std::isfinite(e[i]) ||
                    std::abs(a[i] - e[i]) > 0.15f + 0.02f * std::abs(e[i]))
                    throw std::runtime_error("cached logits differ from full forward at prefix " +
                                             std::to_string(offset + count) + ", vocab index " +
                                             std::to_string(i));
            }
        };
        check_cached_logits(0, 2, model.forward(upload(0, 2)).cpu());
        check_cached_logits(2, 1, model.forward(upload(0, 3)).cpu());
        check_cached_logits(3, 1, logits_cpu);

        Qwen3KVCache workspace_cache(cfg, seq_len);
        Qwen3Workspace workspace(cfg, 1);
        model.forward(upload(0, 3), &workspace_cache);
        Tensor workspace_logits = model.forward(upload(3, 1), &workspace_cache, &workspace).cpu();
        const auto* workspace_values = workspace_logits.data_ptr<float>();
        const auto* expected_values = logits_cpu.data_ptr<float>();
        for (int64_t i = 0; i < workspace_logits.numel(); ++i) {
            if (!std::isfinite(workspace_values[i]) ||
                std::abs(workspace_values[i] - expected_values[i]) >
                    0.15f + 0.02f * std::abs(expected_values[i]))
                throw std::runtime_error("workspace decode logits differ from non-workspace forward");
        }

        bool rejected = false;
        try {
            model.forward(upload(0, 1), &cache);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected || cache.length() != seq_len)
            throw std::runtime_error("full KV cache accepted another token or changed length");
        std::cout << "✓ Cached and workspace decode logits match full forward; capacity overflow rejected\n";

        std::cout << "\n[PASS] Forward pass test completed successfully!\n";
        return 0;

    } catch (const std::exception& e) {
        std::cerr << "[FAIL] Error: " << e.what() << "\n";
        return 1;
    }
}
