// Test-only C ABI so torch.profiler can capture tiny-llama in the same process.
#include "tinyllama/qwen3_model.h"
#include "tinyllama/tokenizer.h"

#include <algorithm>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace tinyllama;

struct Session {
    Qwen3Model model;
    std::vector<int32_t> prompt_ids;
    std::optional<Qwen3KVCache> cache;
    std::optional<Qwen3Workspace> workspace;
    int32_t next_id = 0;

    Session(const char* model_dir, const char* prompt, int64_t decode_steps)
        : model(model_dir) {
        const Qwen3Tokenizer tokenizer((std::filesystem::path(model_dir) / "tokenizer.json").string());
        prompt_ids = tokenizer.encode(std::string("<|im_start|>user\n") + prompt +
                                      "<|im_end|>\n<|im_start|>assistant\n");
        const auto& cfg = model.config();
        const auto count = static_cast<int64_t>(prompt_ids.size());
        if (count == 0 || count > cfg.max_position_embeddings || decode_steps < 1 ||
            decode_steps > cfg.max_position_embeddings - count)
            throw std::invalid_argument("prompt plus decode steps must fit the model context");
        model.to_cuda();
        cache.emplace(cfg, count + decode_steps);
        workspace.emplace(cfg, 1);
    }

    void step() {
        const bool prefill = cache->length() == 0;
        const auto count = prefill ? static_cast<int64_t>(prompt_ids.size()) : 1;
        Tensor input({1, count}, DType::Int32, Device::CUDA);
        input.copy_from_cpu(prefill ? prompt_ids.data() : &next_id, count * sizeof(int32_t));
        const Tensor logits = model.forward(input, &*cache, prefill ? nullptr : &*workspace).cpu();
        const auto* scores = logits.data_ptr<float>();
        // Match the server's CPU greedy sampling, but ignore EOS for fixed-length profiling.
        next_id = static_cast<int32_t>(std::max_element(scores, scores + logits.numel()) - scores);
    }
};

thread_local std::string last_error;
}  // namespace

extern "C" {

void* tinyllama_profile_create(const char* model_dir, const char* prompt, int64_t decode_steps) {
    try {
        return new Session(model_dir, prompt, decode_steps);
    } catch (const std::exception& e) {
        last_error = e.what();
        return nullptr;
    }
}

int tinyllama_profile_step(void* session) {
    try {
        static_cast<Session*>(session)->step();
        return 0;
    } catch (const std::exception& e) {
        last_error = e.what();
        return -1;
    }
}

const char* tinyllama_profile_error() { return last_error.c_str(); }

void tinyllama_profile_destroy(void* session) { delete static_cast<Session*>(session); }

}  // extern "C"
