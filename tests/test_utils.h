// tests/test_utils.h — 测试公用辅助：命令行模型路径解析 / dtype 工具 / NaN 检查

#pragma once

#include "tinyllama/tensor.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

namespace testutil {

struct ModelArgs {
    std::string model_path;
    std::string config_path;   // 可选，为空时由模型自动读取同目录 config.json
};

// 解析命令行：<model_path> [config_path]
// 返回 false 表示参数缺失/请求帮助，已打印 usage。
inline bool parse_model_args(int argc, char** argv, ModelArgs& args) {
    if (argc < 2 || std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help") {
        std::cerr << "Usage: " << (argc > 0 ? argv[0] : "test")
                  << " <model_path> [config_path]\n"
                  << "  model_path : 模型目录、单个 .safetensors 文件或 *.safetensors.index.json\n"
                  << "  config_path: 可选；不传时自动读取模型同目录下的 config.json\n";
        return false;
    }
    args.model_path = argv[1];
    if (argc >= 3) args.config_path = argv[2];
    return true;
}

inline const char* dtype_name(tinyllama::DType d) {
    switch (d) {
        case tinyllama::DType::Float32:  return "Float32";
        case tinyllama::DType::Float16:  return "Float16";
        case tinyllama::DType::BFloat16: return "BFloat16";
        case tinyllama::DType::Int32:    return "Int32";
        case tinyllama::DType::Int8:     return "Int8";
    }
    return "Unknown";
}

// 检查 CPU tensor 前 max_elems 个元素是否含 NaN（max_elems < 0 检查全部）。
inline bool tensor_has_nan(const tinyllama::Tensor& cpu_tensor, int64_t max_elems = -1) {
    if (cpu_tensor.device() != tinyllama::Device::CPU)
        throw std::invalid_argument("tensor_has_nan expects a CPU tensor");
    int64_t n = cpu_tensor.numel();
    if (max_elems >= 0 && max_elems < n) n = max_elems;
    switch (cpu_tensor.dtype()) {
        case tinyllama::DType::Float32: {
            const float* p = cpu_tensor.data_ptr<float>();
            for (int64_t i = 0; i < n; ++i)
                if (std::isnan(p[i])) return true;
            return false;
        }
        case tinyllama::DType::BFloat16: {
            const uint16_t* p = cpu_tensor.data_ptr<uint16_t>();
            for (int64_t i = 0; i < n; ++i) {
                // BF16: 1 sign + 8 exponent + 7 mantissa; NaN 即指数全 1 且尾数非 0
                uint16_t bits = p[i];
                if ((bits & 0x7F80u) == 0x7F80u && (bits & 0x007Fu) != 0) return true;
            }
            return false;
        }
        default:
            throw std::runtime_error("tensor_has_nan: unsupported dtype");
    }
}

}  // namespace testutil