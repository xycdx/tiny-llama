#pragma once

#include "tensor.h"
#include <string>
#include <unordered_map>

// ─────────────────────────────────────────────────────────────────────────────
//  loader.h — load model weights from .safetensors files
//
//  Usage:
//    auto weights = tinyllama::load_safetensors("model.safetensors");
//    auto weights = tinyllama::load_safetensors("models/Qwen3-8B");  // 分片目录
//    auto weights = tinyllama::load_safetensors(".../model.safetensors.index.json");
//    Tensor wq = weights.at("model.layers.0.self_attn.q_proj.weight");
//
//  All tensors are returned on Device::CPU by default.
//  Call .cuda() on individual tensors to move them to GPU.
//
//  Supported dtypes: F32, F16, BF16 (loaded as BF16),
//                    I32, I64 (I64 truncated to I32).
// ─────────────────────────────────────────────────────────────────────────────

namespace tinyllama {

// Load all tensors from safetensors.
// path 支持：
//   - 单个 .safetensors 文件
//   - HuggingFace 分片索引 *.safetensors.index.json
//   - 模型目录（自动选择 *.safetensors.index.json / model.safetensors /
//     目录下全部 *.safetensors 分片）
// 多文件时合并所有权重，若出现重复 tensor 名会抛异常。
// Throws std::runtime_error on failure.
std::unordered_map<std::string, Tensor>
load_safetensors(const std::string& path);

}  // namespace tinyllama
