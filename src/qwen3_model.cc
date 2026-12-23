// src/qwen3_model.cc — Qwen3 模型权重存储实现

#include "tinyllama/qwen3_model.h"
#include "tinyllama/loader.h"
#include "tinyllama/ops.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>

// 使用 nlohmann/json 解析配置文件
#include "json.hpp"

namespace tinyllama {

namespace fs = std::filesystem;

// ── Qwen3Config ──────────────────────────────────────────────────────────────

Qwen3Config Qwen3Config::from_json(const std::string& config_path) {
    std::ifstream f(config_path);
    if (!f.is_open()) {
        throw std::runtime_error("Failed to open config file: " + config_path);
    }

    nlohmann::json j;
    f >> j;

    Qwen3Config cfg;
    cfg.vocab_size = j.value("vocab_size", 151936);
    cfg.hidden_size = j.value("hidden_size", 1024);
    cfg.intermediate_size = j.value("intermediate_size", 3072);
    cfg.num_hidden_layers = j.value("num_hidden_layers", 28);
    cfg.num_attention_heads = j.value("num_attention_heads", 16);
    cfg.num_key_value_heads = j.value("num_key_value_heads", 8);
    cfg.head_dim = j.value("head_dim", 128);
    cfg.max_position_embeddings = j.value("max_position_embeddings", 40960);
    cfg.rms_norm_eps = j.value("rms_norm_eps", 1e-6);
    cfg.rope_theta = j.value("rope_theta", 1000000.0);
    cfg.hidden_act = j.value("hidden_act", "silu");

    return cfg;
}

Qwen3Workspace::Qwen3Workspace(const Qwen3Config& config, int64_t max_num_tokens)
    : max_num_tokens_(max_num_tokens) {
    if (max_num_tokens <= 0 || config.hidden_size <= 0 || config.intermediate_size <= 0)
        throw std::invalid_argument("Qwen3Workspace: invalid dimensions");
    const auto activation = [max_num_tokens](int64_t width) {
        return std::vector<int64_t>{1, max_num_tokens, width};
    };
    hidden_ = Tensor(activation(config.hidden_size), DType::BFloat16, Device::CUDA);
    norm_ = Tensor(activation(config.hidden_size), DType::BFloat16, Device::CUDA);
    gate_ = Tensor(activation(config.intermediate_size), DType::BFloat16, Device::CUDA);
    up_ = Tensor(activation(config.intermediate_size), DType::BFloat16, Device::CUDA);
    ffn_out_ = Tensor(activation(config.hidden_size), DType::BFloat16, Device::CUDA);
}

Qwen3KVCache::Qwen3KVCache(const Qwen3Config& config, int64_t capacity, int64_t batch_size)
    : batch_size_(batch_size), capacity_(capacity) {
    if (batch_size <= 0 || capacity <= 0 || capacity > config.max_position_embeddings ||
        config.num_hidden_layers <= 0 || config.num_key_value_heads <= 0 || config.head_dim <= 0)
        throw std::invalid_argument("Qwen3KVCache: invalid cache dimensions or capacity");

    const std::vector<int64_t> shape{batch_size, capacity, config.num_key_value_heads, config.head_dim};
    layers_.reserve(config.num_hidden_layers);
    for (int64_t i = 0; i < config.num_hidden_layers; ++i) {
        layers_.push_back({Tensor(shape, DType::BFloat16, Device::CUDA),
                           Tensor(shape, DType::BFloat16, Device::CUDA)});
    }
}

// ── Qwen3Model ───────────────────────────────────────────────────────────────

Qwen3Model::Qwen3Model(const std::string& model_path,
                       const std::string& config_path) {
    // Prefer an explicitly supplied config; otherwise auto-discover it beside
    // the model and infer dimensions from weights only when none is available.
    std::error_code ec;
    fs::path p(model_path);
    fs::path dir = fs::is_directory(p, ec) ? p : p.parent_path();
    fs::path cfg = config_path.empty() ? dir / "config.json" : fs::path(config_path);
    bool has_cfg = fs::is_regular_file(cfg, ec);
    if (has_cfg) config_ = Qwen3Config::from_json(cfg.string());
    if (has_cfg && config_.head_dim != 128)
        throw std::invalid_argument("Qwen3: FlashAttention-3 requires head_dim=128");

    // Load all floating weights directly into BF16 storage.
    weights_ = load_safetensors(model_path);

    // 从权重推断配置
    if (!has_cfg) {
        infer_config_from_weights();
    }
}

void Qwen3Model::infer_config_from_weights() {
    // 从 embedding 推断 vocab_size 和 hidden_size
    if (has_weight("model.embed_tokens.weight")) {
        const auto& emb = get_embedding();
        if (emb.ndim() == 2) {
            config_.vocab_size = emb.dim(0);
            config_.hidden_size = emb.dim(1);
        }
    }

    // 从第一层的权重推断其他配置
    if (has_weight("model.layers.0.mlp.gate_proj.weight")) {
        const auto& gate = get_layer_weight(0, "mlp.gate_proj.weight");
        if (gate.ndim() == 2) {
            config_.intermediate_size = gate.dim(0);
        }
    }

    // Without config.json, infer head counts using the compiled FA3 head width.
    int64_t q_dim = -1, k_dim = -1;
    if (has_weight("model.layers.0.self_attn.q_proj.weight")) {
        const auto& q = get_layer_weight(0, "self_attn.q_proj.weight");
        if (q.ndim() == 2) q_dim = q.dim(0);
    }
    if (has_weight("model.layers.0.self_attn.k_proj.weight")) {
        const auto& k = get_layer_weight(0, "self_attn.k_proj.weight");
        if (k.ndim() == 2) k_dim = k.dim(0);
    }
    constexpr int64_t hd = 128;
    if (q_dim <= 0 || k_dim <= 0 || q_dim % hd || k_dim % hd || q_dim % k_dim)
        throw std::invalid_argument("Qwen3: incompatible FA3 projection dimensions");
    for (const auto* key : {"model.layers.0.self_attn.q_norm.weight", "model.layers.0.self_attn.k_norm.weight"})
        if (has_weight(key) && get_weight(key).numel() != hd)
            throw std::invalid_argument("Qwen3: FlashAttention-3 requires head_dim=128");
    config_.head_dim = hd;
    config_.num_attention_heads = q_dim / hd;
    config_.num_key_value_heads = k_dim / hd;

    // 统计层数
    config_.num_hidden_layers = 0;
    for (int i = 0; i < 100; ++i) {  // 最多检查 100 层
        std::string key = "model.layers." + std::to_string(i) +
                         ".self_attn.q_proj.weight";
        if (has_weight(key)) {
            config_.num_hidden_layers = i + 1;
        } else {
            break;
        }
    }

    // 设置默认值
    config_.max_position_embeddings = 40960;
    config_.rms_norm_eps = 1e-6;
    config_.rope_theta = 1000000.0;
    config_.hidden_act = "silu";
}

Tensor& Qwen3Model::get_layer_weight(int layer_idx, const std::string& name) {
    std::string full_name = "model.layers." + std::to_string(layer_idx) +
                           "." + name;
    return get_weight(full_name);
}

const Tensor& Qwen3Model::get_layer_weight(int layer_idx,
                                           const std::string& name) const {
    std::string full_name = "model.layers." + std::to_string(layer_idx) +
                           "." + name;
    return get_weight(full_name);
}

Tensor& Qwen3Model::get_weight(const std::string& name) {
    auto it = weights_.find(name);
    if (it == weights_.end()) {
        throw std::runtime_error("Weight not found: " + name);
    }
    return it->second;
}

const Tensor& Qwen3Model::get_weight(const std::string& name) const {
    auto it = weights_.find(name);
    if (it == weights_.end()) {
        throw std::runtime_error("Weight not found: " + name);
    }
    return it->second;
}

std::vector<std::string> Qwen3Model::weight_names() const {
    std::vector<std::string> names;
    names.reserve(weights_.size());
    for (const auto& [name, _] : weights_) {
        names.push_back(name);
    }
    return names;
}

size_t Qwen3Model::num_parameters() const {
    size_t total = 0;
    for (const auto& [_, tensor] : weights_) {
        total += static_cast<size_t>(tensor.numel());
    }
    return total;
}

size_t Qwen3Model::memory_bytes() const {
    size_t total = 0;
    for (const auto& [_, tensor] : weights_) {
        total += static_cast<size_t>(tensor.numel()) *
                 dtype_size(tensor.dtype());
    }
    return total;
}

void Qwen3Model::to_cuda() {
    for (auto& [_, tensor] : weights_) {
        if (tensor.device() == Device::CPU) {
            tensor = tensor.cuda();
        }
    }
}

void Qwen3Model::to_cpu() {
    for (auto& [_, tensor] : weights_) {
        if (tensor.device() == Device::CUDA) {
            tensor = tensor.cpu();
        }
    }
}

// ── 推理功能 ─────────────────────────────────────────────────────────────────

Tensor Qwen3Model::forward_layer(const Tensor& x, int layer_idx,
                                Qwen3KVCache::Layer* cache, int64_t pos_offset,
                                Qwen3Workspace* workspace) const {
    // Qwen3 Transformer Layer (简化版本)
    // 1. Input RMSNorm + Self-Attention + Residual
    // 2. Post-Attention RMSNorm + FFN + Residual

    const auto& cfg = config_;
    if (workspace) {
        const int64_t tokens = x.dim(1);
        if (tokens > workspace->max_num_tokens_)
            throw std::invalid_argument("forward: input exceeds workspace token capacity");
        Tensor norm = workspace->norm_.prefix({1, tokens, cfg.hidden_size});
        Tensor gate = workspace->gate_.prefix({1, tokens, cfg.intermediate_size});
        Tensor up = workspace->up_.prefix({1, tokens, cfg.intermediate_size});
        Tensor hidden = workspace->hidden_.prefix({1, tokens, cfg.hidden_size});
        // Each output projection is consumed by its residual add before the next one.
        Tensor projected = workspace->ffn_out_.prefix({1, tokens, cfg.hidden_size});
        ops::rms_norm_into(x, get_layer_weight(layer_idx, "input_layernorm.weight"),
                           norm, cfg.rms_norm_eps);
        std::string qn_name = "model.layers." + std::to_string(layer_idx) +
                              ".self_attn.q_norm.weight";
        std::string kn_name = "model.layers." + std::to_string(layer_idx) +
                              ".self_attn.k_norm.weight";
        ops::mha(norm,
            get_layer_weight(layer_idx, "self_attn.q_proj.weight"),
            get_layer_weight(layer_idx, "self_attn.k_proj.weight"),
            get_layer_weight(layer_idx, "self_attn.v_proj.weight"),
            get_layer_weight(layer_idx, "self_attn.o_proj.weight"),
            cfg.num_attention_heads, cfg.num_key_value_heads,
            cache ? &cache->k : nullptr, cache ? &cache->v : nullptr, pos_offset,
            static_cast<float>(cfg.rope_theta),
            has_weight(qn_name) ? &get_layer_weight(layer_idx, "self_attn.q_norm.weight") : nullptr,
            has_weight(kn_name) ? &get_layer_weight(layer_idx, "self_attn.k_norm.weight") : nullptr,
            static_cast<float>(cfg.rms_norm_eps), &workspace->attention_, &projected);
        ops::add_into(x, projected, hidden);
        ops::rms_norm_into(hidden, get_layer_weight(layer_idx, "post_attention_layernorm.weight"),
                           norm, cfg.rms_norm_eps);
        ops::linear_into(norm, get_layer_weight(layer_idx, "mlp.gate_proj.weight"), gate);
        ops::linear_into(norm, get_layer_weight(layer_idx, "mlp.up_proj.weight"), up);
        ops::silu_into(gate, gate);
        ops::mul_into(gate, up, gate);
        ops::linear_into(gate, get_layer_weight(layer_idx, "mlp.down_proj.weight"), projected);
        ops::add_into(hidden, projected, hidden);
        return hidden;
    }

    // ── Self-Attention ──
    // Input RMSNorm
    const auto& ln1_weight = get_layer_weight(layer_idx, "input_layernorm.weight");
    Tensor normed = ops::rms_norm(x, ln1_weight, cfg.rms_norm_eps);

    // Q, K, V projections
    const auto& wq = get_layer_weight(layer_idx, "self_attn.q_proj.weight");
    const auto& wk = get_layer_weight(layer_idx, "self_attn.k_proj.weight");
    const auto& wv = get_layer_weight(layer_idx, "self_attn.v_proj.weight");
    const auto& wo = get_layer_weight(layer_idx, "self_attn.o_proj.weight");

    std::string qn_name = "model.layers." + std::to_string(layer_idx) +
                          ".self_attn.q_norm.weight";
    std::string kn_name = "model.layers." + std::to_string(layer_idx) +
                          ".self_attn.k_norm.weight";

    // 使用 MHA op（支持 GQA + Qwen3 QK-Norm + RoPE theta）
    Tensor attn_output = ops::mha(
        normed, wq, wk, wv, wo,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cache ? &cache->k : nullptr,
        cache ? &cache->v : nullptr,
        pos_offset,
        static_cast<float>(cfg.rope_theta),
        has_weight(qn_name)
            ? &get_layer_weight(layer_idx, "self_attn.q_norm.weight") : nullptr,
        has_weight(kn_name)
            ? &get_layer_weight(layer_idx, "self_attn.k_norm.weight") : nullptr,
        static_cast<float>(cfg.rms_norm_eps)
    );

    // Residual connection
    Tensor hidden = ops::add(x, attn_output);

    // ── FFN (SwiGLU) ──
    // Post-attention RMSNorm
    const auto& ln2_weight = get_layer_weight(layer_idx, "post_attention_layernorm.weight");
    normed = ops::rms_norm(hidden, ln2_weight, cfg.rms_norm_eps);

    // SwiGLU: gate_proj, up_proj, down_proj
    const auto& w_gate = get_layer_weight(layer_idx, "mlp.gate_proj.weight");
    const auto& w_up = get_layer_weight(layer_idx, "mlp.up_proj.weight");
    const auto& w_down = get_layer_weight(layer_idx, "mlp.down_proj.weight");

    Tensor gate = ops::linear(normed, w_gate);
    Tensor up = ops::linear(normed, w_up);

    // SwiGLU: silu(gate) * up
    Tensor activated = ops::mul(ops::silu(gate), up);

    // Down projection
    Tensor ffn_output = ops::linear(activated, w_down);

    // Residual connection
    hidden = ops::add(hidden, ffn_output);

    return hidden;
}

Tensor Qwen3Model::forward_hidden(const Tensor& input_ids, Qwen3KVCache* cache,
                                  Qwen3Workspace* workspace) const {
    const int64_t pos_offset = cache ? cache->length_ : 0;

    // Host-side progress only; use CUDA_LAUNCH_BLOCKING=1 for synchronous diagnosis.
    const bool trace = std::getenv("TINYLLAMA_TRACE_FORWARD") != nullptr;
    if (trace) std::fprintf(stderr, "[forward] embedding\n");
    const auto& emb_table = get_embedding();
    Tensor hidden = ops::embedding(emb_table, input_ids);  // [batch, seq, hidden_size]

    // 2. Transformer layers
    for (int i = 0; i < config_.num_hidden_layers; ++i) {
        if (trace) std::fprintf(stderr, "[forward] layer %d/%lld\n", i + 1,
                                static_cast<long long>(config_.num_hidden_layers));
        hidden = forward_layer(hidden, i, cache ? &cache->layers_[i] : nullptr,
                               pos_offset, workspace);
    }
    if (trace) std::fprintf(stderr, "[forward] transformer layers complete\n");
    return hidden;
}

Tensor Qwen3Model::forward(const Tensor& input_ids, Qwen3KVCache* cache,
                          Qwen3Workspace* workspace) const {
    if (input_ids.ndim() != 2 || input_ids.dim(0) != 1 || input_ids.dim(1) < 1)
        throw std::invalid_argument("forward: expected [1, seq_len] with seq_len > 0");

    const int64_t seq_len = input_ids.dim(1);
    if (workspace && (!cache || seq_len != 1))
        throw std::invalid_argument("forward: workspace currently supports cached single-token decode only");
    if (workspace && workspace->max_num_tokens_ < seq_len)
        throw std::invalid_argument("forward: input exceeds workspace token capacity");
    if (cache) {
        if (cache->batch_size_ != input_ids.dim(0) ||
            cache->layers_.size() != static_cast<size_t>(config_.num_hidden_layers) ||
            cache->layers_.front().k.dim(2) != config_.num_key_value_heads ||
            cache->layers_.front().k.dim(3) != config_.head_dim)
            throw std::invalid_argument("forward: KV cache does not match input or model dimensions");
        if (seq_len > cache->capacity_ - cache->length_ ||
            seq_len > config_.max_position_embeddings - cache->length_)
            throw std::invalid_argument("forward: input exceeds KV cache or model context capacity");
    }

    Tensor hidden = forward_hidden(input_ids, cache, workspace);
    // The final norm and projection are row-local. Keep hidden alive for this view.
    const int64_t width = hidden.dim(-1);
    const size_t offset = (hidden.numel() - width) * dtype_size(hidden.dtype());
    Tensor last(hidden.data_ptr<uint8_t>() + offset, {1, 1, width}, {width, width, 1},
                hidden.dtype(), hidden.device());
    Tensor normed = ops::rms_norm(last, get_norm(), config_.rms_norm_eps);
    Tensor logits = ops::linear_fp32(normed, get_lm_head());
    if (cache) cache->length_ += seq_len;
    return logits;
}

}  // namespace tinyllama
