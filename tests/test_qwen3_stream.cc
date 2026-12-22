// tests/test_qwen3_stream.cc — 输入一条文本，直接执行模型 forward，逐 token 流式打印推理结果
//
// 不启动 HTTP server，只在本进程内完成：
//   text -> tokenizer.encode(ChatML prompt) -> 循环 forward + greedy sample
//        -> 每生成一个 token 立即 decode 并 flush 输出
//
// 运行：
//   ./tests/test_qwen3_stream <model_path> <text> [max_tokens]
//       [--config <config_path>] [--tokenizer <tokenizer.json>] [--raw]
//
//   model_path : 模型目录、单个 .safetensors 或 *.safetensors.index.json
//   text       : 输入文本（默认套用 Qwen3 ChatML 模板；--raw 时直接编码）
//   max_tokens : 最大生成 token 数，默认 32
//   --config   : 可选，默认自动读取模型同目录 config.json
//   --tokenizer: 可选，默认自动读取模型同目录 tokenizer.json
//   --raw      : 不套 ChatML 模板，直接对 text 做 encode

#include "tinyllama/qwen3_model.h"
#include "tinyllama/tensor.h"
#include "tinyllama/tokenizer.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tinyllama;

struct Args {
    std::string model_path;
    std::string text;
    int max_tokens = 32;
    std::string config_path;
    std::string tokenizer_path;
    bool raw = false;
};

static void print_usage(const char* prog) {
    fprintf(stderr,
            "Usage: %s <model_path> <text> [max_tokens]"
            " [--config <path>] [--tokenizer <path>] [--raw]\n",
            prog);
}

static bool parse_args(int argc, char** argv, Args& args) {
    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return false;
        } else if (a == "--config" && i + 1 < argc) {
            args.config_path = argv[++i];
        } else if (a == "--tokenizer" && i + 1 < argc) {
            args.tokenizer_path = argv[++i];
        } else if (a == "--raw") {
            args.raw = true;
        } else if (!a.empty() && a[0] == '-' && a.size() > 1) {
            fprintf(stderr, "Unknown option: %s\n", a.c_str());
            print_usage(argv[0]);
            return false;
        } else {
            positional.push_back(a);
        }
    }
    if (positional.size() < 2) {
        print_usage(argv[0]);
        return false;
    }
    args.model_path = positional[0];
    args.text = positional[1];
    if (positional.size() >= 3) {
        try {
            args.max_tokens = std::stoi(positional[2]);
        } catch (const std::exception&) {
            fprintf(stderr, "Invalid max_tokens: %s\n", positional[2].c_str());
            return false;
        }
        if (args.max_tokens <= 0 || args.max_tokens > 4096) {
            fprintf(stderr, "max_tokens must be in [1, 4096]\n");
            return false;
        }
    }
    return true;
}

static std::filesystem::path model_dir(const std::string& model_path) {
    std::error_code ec;
    std::filesystem::path p(model_path);
    return std::filesystem::is_directory(p, ec) ? p : p.parent_path();
}

static std::string resolve_tokenizer(const Args& args) {
    if (!args.tokenizer_path.empty()) return args.tokenizer_path;
    if (args.model_path.empty()) return "";
    std::error_code ec;
    auto candidate = model_dir(args.model_path) / "tokenizer.json";
    if (std::filesystem::is_regular_file(candidate, ec))
        return candidate.string();
    return "";
}

// ChatML prompt，与 server.cc build_prompt 保持一致
static std::string build_chat_prompt(const std::string& user_text) {
    return "<|im_start|>user\n" + user_text + "<|im_end|>\n<|im_start|>assistant\n";
}

// 返回从 from 开始、只包含完整 UTF-8 字符的结束位置
static size_t utf8_safe_end(const std::string& s, size_t from) {
    size_t i = from;
    while (i < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        size_t len;
        if (c < 0x80) len = 1;
        else if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        else { ++i; continue; }
        if (i + len > s.size()) break;
        bool valid = true;
        for (size_t k = 1; k < len; ++k) {
            if ((static_cast<unsigned char>(s[i + k]) & 0xC0) != 0x80) {
                valid = false;
                break;
            }
        }
        if (!valid) { ++i; continue; }
        i += len;
    }
    return i;
}

static int32_t greedy_sample(const float* logits, int64_t vocab_size) {
    int32_t best_id = 0;
    float best_val = logits[0];
    for (int64_t i = 1; i < vocab_size; ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_id = static_cast<int32_t>(i);
        }
    }
    if (!std::isfinite(best_val))
        throw std::runtime_error("non-finite logits (NaN/Inf)");
    return best_id;
}

int main(int argc, char** argv) {
    Args args;
    if (!parse_args(argc, argv, args)) return 1;

    std::cout << "=== Qwen3 Direct Forward Streaming Test ===\n\n";

    try {
        std::string tokenizer_path = resolve_tokenizer(args);
        if (tokenizer_path.empty())
            throw std::runtime_error("tokenizer.json not found; pass --tokenizer <path>");

        std::cout << "Loading tokenizer: " << tokenizer_path << "\n";
        Qwen3Tokenizer tokenizer(tokenizer_path);

        std::cout << "Loading model: " << args.model_path << "\n";
        auto t_load0 = std::chrono::steady_clock::now();
        Qwen3Model model = args.config_path.empty()
            ? Qwen3Model(args.model_path)
            : Qwen3Model(args.model_path, args.config_path);
        model.to_cuda();
        auto t_load1 = std::chrono::steady_clock::now();
        const auto& cfg = model.config();
        std::cout << "✓ Model on CUDA, vocab=" << cfg.vocab_size
                  << " hidden=" << cfg.hidden_size
                  << " layers=" << cfg.num_hidden_layers
                  << " (" << std::fixed << std::chrono::duration<double>(t_load1 - t_load0).count()
                  << "s)\n\n";

        // 1. 编码输入文本
        std::string prompt = args.raw ? args.text : build_chat_prompt(args.text);
        std::vector<int32_t> ids = tokenizer.encode(prompt);
        if (ids.empty())
            throw std::runtime_error("tokenizer.encode returned no tokens");
        const int prompt_tokens = static_cast<int>(ids.size());
        const int64_t vocab_size = cfg.vocab_size;

        std::cout << "Prompt tokens: " << prompt_tokens << "\n";
        std::cout << "Max new tokens: " << args.max_tokens << "\n";
        std::cout << ">>> " << args.text << "\n<<< ";
        std::cout.flush();

        // 2. 自回归 greedy 解码，逐 token 输出
        auto t0 = std::chrono::steady_clock::now();
        std::string pending;          // 尚未完整的 UTF-8 字节
        std::string output_text;
        int generated = 0;
        std::string finish_reason = "length";
        bool first_token = true;
        double first_token_ms = 0.0;

        Qwen3KVCache cache(cfg, static_cast<int64_t>(ids.size()) + args.max_tokens);
        for (int step = 0; step < args.max_tokens; ++step) {
            const int64_t offset = cache.length();
            const int64_t count = static_cast<int64_t>(ids.size()) - offset;
            Tensor input_ids({1, count}, DType::Int32, Device::CUDA);
            input_ids.copy_from_cpu(ids.data() + offset, count * sizeof(int32_t));

            Tensor logits = model.forward(input_ids, &cache).cpu();
            if (logits.dtype() != DType::Float32 ||
                logits.numel() != vocab_size)
                throw std::runtime_error("expected [1, 1, vocab_size] FP32 logits");

            int32_t next_id = greedy_sample(logits.data_ptr<float>(), vocab_size);

            if (first_token) {
                first_token_ms =
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
                first_token = false;
            }

            if (next_id == Qwen3Tokenizer::kImEndId ||
                next_id == Qwen3Tokenizer::kEotId) {
                finish_reason = "stop";
                break;
            }

            std::string bytes = tokenizer.decode({next_id});
            if (bytes.empty())
                throw std::runtime_error("undecodable token id=" +
                                         std::to_string(next_id));
            pending += bytes;
            size_t safe = utf8_safe_end(pending, 0);
            if (safe > 0) {
                std::string piece = pending.substr(0, safe);
                pending.erase(0, safe);
                output_text += piece;
                std::cout << piece << std::flush;
            }

            ids.push_back(next_id);
            ++generated;
        }

        auto t1 = std::chrono::steady_clock::now();
        double elapsed_s = std::chrono::duration<double>(t1 - t0).count();
        std::cout << "\n\n";

        std::cout << "=== Stats ===\n";
        std::cout << "  prompt_tokens          : " << prompt_tokens << "\n";
        std::cout << "  completion_tokens      : " << generated << "\n";
        std::cout << "  finish_reason          : " << finish_reason << "\n";
        std::cout << "  first_token_latency    : " << first_token_ms << " ms\n";
        std::cout << "  total_time             : " << elapsed_s << " s\n";
        if (elapsed_s > 0)
            std::cout << "  speed                  : "
                      << (generated / elapsed_s) << " tok/s\n";
        if (!pending.empty())
            std::cout << "  pending_utf8_bytes     : " << pending.size()
                      << " (truncated mid-character at max_tokens)\n";

        // 3. 校验
        bool ok = true;
        auto check = [&](const char* name, bool cond, const std::string& detail = "") {
            std::cout << "  [" << (cond ? "PASS" : "FAIL") << "] " << name;
            if (!cond && !detail.empty()) std::cout << "  (" << detail << ")";
            std::cout << "\n";
            if (!cond) ok = false;
        };
        check("generated at least one token", generated > 0);
        check("finish_reason in (stop, length)",
              finish_reason == "stop" || finish_reason == "length");
        check("decoded output is non-empty", !output_text.empty());

        if (!ok) {
            std::cerr << "\n[FAIL] Direct forward streaming test failed\n";
            return 1;
        }
        std::cout << "\n[PASS] Direct forward streaming test completed successfully!\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\n[FAIL] Error: " << e.what() << "\n";
        return 1;
    }
}