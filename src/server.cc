// server.cc — OpenAI-compatible /v1/chat/completions server
//
// 仅支持 POST /v1/chat/completions，单次同步推理（greedy decode）。
// 协议参考 https://platform.openai.com/docs/api-reference/chat/create
// 支持非流式响应，以及 "stream": true 的 SSE 流式响应（text/event-stream）。
//
// 启动方式:
//   ./server --model   models/Qwen3-8B \
//            [--config  models/Qwen3-8B/config.json] \
//            [--port    8080]                   \
//            [--host    0.0.0.0]                \
//            [--max-tokens 512]
//   --model 可以是单个 .safetensors 文件、*.safetensors.index.json 或模型目录
//   （目录/分片会自动合并加载）；--tokenizer / --config 不传时自动读取模型同目录下的
//   tokenizer.json / config.json。--config 仍建议显式提供（尤其是无 config.json 的
//   单文件权重：仅靠权重推断 head_dim 存在歧义，Qwen3 常见取值为 64/128）。
//

#include "httplib.h"
#include "json.hpp"
#include "tinyllama/qwen3_model.h"
#include "tinyllama/tensor.h"
#include "tinyllama/tokenizer.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <cmath>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

using json = nlohmann::json;
using namespace tinyllama;

// ─────────────────────────────────────────────────────────────────────────────
//  CLI 参数
// ─────────────────────────────────────────────────────────────────────────────
struct ServerArgs {
    std::string model_path;
    std::string tokenizer_path;   // tokenizer.json
    std::string config_path;      // config.json
    std::string host         = "0.0.0.0";
    int         port         = 8080;
    int         max_new_tokens = 512;
};

static void print_usage(const char* prog) {
    fprintf(stderr,
        "Usage: %s --model <path> [--tokenizer <path>]"
        " [--config <path>] [--host <h>] [--port <p>] [--max-tokens <n>]\n"
        , prog);
}

// --tokenizer 未显式指定时，尝试模型目录（或模型文件所在目录）下的 tokenizer.json
static std::string resolve_tokenizer_path(const ServerArgs& args) {
    if (!args.tokenizer_path.empty()) return args.tokenizer_path;
    if (args.model_path.empty()) return "";
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path p(args.model_path);
    fs::path dir = fs::is_directory(p, ec) ? p : p.parent_path();
    fs::path candidate = dir / "tokenizer.json";
    if (fs::is_regular_file(candidate, ec))
        return candidate.string();
    return "";
}

static ServerArgs parse_args(int argc, char** argv) {
    ServerArgs args;
    for (int i = 1; i < argc; ++i) {
        std::string key(argv[i]);
        if ((key == "--model" || key == "-m") && i + 1 < argc) {
            args.model_path = argv[++i];
        } else if ((key == "--config" || key == "-c") && i + 1 < argc) {
            args.config_path = argv[++i];
        } else if (key == "--host" && i + 1 < argc) {
            args.host = argv[++i];
        } else if (key == "--port" && i + 1 < argc) {
            args.port = std::stoi(argv[++i]);
        } else if (key == "--max-tokens" && i + 1 < argc) {
            args.max_new_tokens = std::stoi(argv[++i]);
        } else if (key == "--help" || key == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        }
    }

    return args;
}

// ─────────────────────────────────────────────────────────────────────────────
//  Qwen3 chat 模板
//
//  格式（ChatML）：
//    <|im_start|>system
//    {content}<|im_end|>
//    <|im_start|>user
//    {content}<|im_end|>
//    <|im_start|>assistant
//    （等待模型生成）
// ─────────────────────────────────────────────────────────────────────────────
static std::string build_prompt(const json& messages) {
    std::string prompt;
    for (const auto& msg : messages) {
        std::string role    = msg.value("role",    "user");
        std::string content = msg.value("content", "");
        prompt += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
    }
    prompt += "<|im_start|>assistant\n";
    return prompt;
}

// ─────────────────────────────────────────────────────────────────────────────
//  greedy sampling
// ─────────────────────────────────────────────────────────────────────────────
// todo：支持top k top p
static int32_t greedy_sample(const float* logits, int64_t vocab_size) {
    int32_t best_id  = 0;
    float   best_val = logits[0];
    for (int64_t i = 1; i < vocab_size; ++i) {
        if (logits[i] > best_val) { best_val = logits[i]; best_id = static_cast<int32_t>(i); }
    }
    return best_id;
}

// ─────────────────────────────────────────────────────────────────────────────
//  流式输出（SSE）辅助
// ─────────────────────────────────────────────────────────────────────────────

// 从 from 开始扫描，返回只包含完整 UTF-8 字符的结束位置。
// 末尾不完整的多字节字符暂不输出，等后续 token 补齐后再发。
static size_t utf8_safe_end(const std::string& s, size_t from) {
    size_t i = from;
    while (i < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        size_t len;
        if (c < 0x80) len = 1;
        else if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        else { ++i; continue; }                 // 非法首字节，跳过
        if (i + len > s.size()) break;          // 尾部字符不完整，等待后续字节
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

// Generation state belongs to one request, not to the shared model.
struct Generation {
    std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point decode_started;
    int64_t decode_steps = 0;
    std::shared_ptr<Qwen3Model> model;
    const Qwen3Tokenizer* tokenizer = nullptr;
    std::vector<int32_t> ids;
    std::optional<Qwen3KVCache> cache;
    std::shared_ptr<Qwen3Workspace> workspace;
    std::mutex* workspace_mutex = nullptr;
    std::string text;
    std::string resp_id;
    std::string model_name;
    int64_t created = 0;
    int max_new_tokens = 0;
    int prompt_tokens = 0;
    size_t emitted_bytes = 0;

    int completion_tokens() const { return static_cast<int>(ids.size()) - prompt_tokens; }

    // Decode-only throughput: single-token cached forward steps after prefill.
    double decode_tps() const {
        if (decode_steps <= 0) return 0.0;
        double seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - decode_started).count();
        return seconds > 0.0 ? static_cast<double>(decode_steps) / seconds : 0.0;
    }

    std::string tps_str() const {
        char buf[32];
        snprintf(buf, sizeof(buf), " decode_tps=%.1f", decode_tps());
        return buf;
    }

    void trace(const std::string& event) const {
        auto elapsed = std::chrono::steady_clock::now() - started;
        fprintf(stderr, "[server] %s +%.1fms %s\n", resp_id.c_str(),
                std::chrono::duration<double, std::milli>(elapsed).count(), event.c_str());
    }

    // Both response modes sample exactly one token per step. The blocking D2H
    // copy also waits for any GPU work still pending when forward returns.
    const char* step() {
        // Allocate on the first step so SSE can still send its role chunk first.
        if (!cache) {
            cache.emplace(model->config(), static_cast<int64_t>(prompt_tokens) + max_new_tokens);
        }
        const int64_t offset = cache->length();
        const int64_t count = static_cast<int64_t>(ids.size()) - offset;
        Tensor input({1, count}, DType::Int32, Device::CUDA);
        input.copy_from_cpu(ids.data() + offset, count * sizeof(int32_t));
        std::unique_lock<std::mutex> workspace_lock;
        if (completion_tokens() > 0) {
            // Steps after prefill are single-token cached decode steps.
            if (decode_steps == 0) decode_started = std::chrono::steady_clock::now();
            ++decode_steps;
        }
        Tensor logits;
        if (count == 1) {
            if (!workspace || !workspace_mutex)
                throw std::runtime_error("decode workspace is not initialized");
            workspace_lock = std::unique_lock<std::mutex>(*workspace_mutex);
            logits = model->forward(input, &*cache, workspace.get());
        } else {
            logits = model->forward(input, &*cache);
        }
        if (logits.dtype() != DType::Float32 || logits.numel() != model->config().vocab_size ||
            logits.numel() == 0)
            throw std::runtime_error("expected one row of FP32 logits");
        Tensor cpu = logits.cpu();
        int32_t id = greedy_sample(cpu.data_ptr<float>(), cpu.numel());
        if (id == Qwen3Tokenizer::kImEndId || id == Qwen3Tokenizer::kEotId) return "stop";

        // Byte-level BPE tokens can split a UTF-8 code point across steps.
        std::string bytes = tokenizer->decode({id});
        if (bytes.empty()) throw std::runtime_error("undecodable token id=" + std::to_string(id));
        text += bytes;
        ids.push_back(id);
        if (completion_tokens() % 32 == 0)
            trace("generated=" + std::to_string(completion_tokens()) + tps_str());
        return completion_tokens() >= max_new_tokens ? "length" : nullptr;
    }
};

static std::string sse_chunk(const Generation& st, const json& delta,
                             const char* finish_reason,
                             const json* usage = nullptr) {
    json chunk = {
        {"id", st.resp_id},
        {"object", "chat.completion.chunk"},
        {"created", st.created},
        {"model", st.model_name},
        {"choices", json::array({json{
            {"index", 0},
            {"delta", delta},
            {"finish_reason", finish_reason ? json(finish_reason) : json(nullptr)}
        }})}
    };
    if (usage) chunk["usage"] = *usage;
    return "data: " + chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
}

// ─────────────────────────────────────────────────────────────────────────────
//  生成请求 ID
// ─────────────────────────────────────────────────────────────────────────────
static std::string make_id() {
    static std::atomic<uint64_t> counter{0};
    return "chatcmpl-" + std::to_string(counter.fetch_add(1));
}

// ─────────────────────────────────────────────────────────────────────────────
//  构造 OpenAI chat/completions 响应
// ─────────────────────────────────────────────────────────────────────────────
static json make_response(const std::string& id,
                           const std::string& model_name,
                           const std::string& content,
                           const std::string& finish_reason,
                           int prompt_tokens,
                           int completion_tokens) {
    int64_t ts = static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
    return json{
        {"id",      id},
        {"object",  "chat.completion"},
        {"created", ts},
        {"model",   model_name},
        {"choices", json::array({json{
            {"index", 0},
            {"message", json{{"role", "assistant"}, {"content", content}}},
            {"finish_reason", finish_reason}
        }})},
        {"usage", json{
            {"prompt_tokens",     prompt_tokens},
            {"completion_tokens", completion_tokens},
            {"total_tokens",      prompt_tokens + completion_tokens}
        }}
    };
}

// ─────────────────────────────────────────────────────────────────────────────
//  SSE provider: send the role before any GPU work, then one step per callback.
// ─────────────────────────────────────────────────────────────────────────────
static bool stream_step(Generation& st, size_t offset, httplib::DataSink& sink) {
    auto send = [&](const std::string& data) {
        if (sink.write(data.data(), data.size())) return true;
        st.trace("SSE write failed");
        return false;
    };
    try {
        if (offset == 0) {
            if (!send(sse_chunk(st, {{"role", "assistant"}}, nullptr))) return false;
            st.trace("SSE role sent");
            return true;
        }
        const char* reason = st.step();
        // At EOS/length, serialize a truncated final character as U+FFFD, just
        // like the non-streaming JSON response. Otherwise wait for more bytes.
        size_t end = reason ? st.text.size() : utf8_safe_end(st.text, st.emitted_bytes);
        if (end > st.emitted_bytes) {
            auto delta = st.text.substr(st.emitted_bytes, end - st.emitted_bytes);
            if (!send(sse_chunk(st, {{"content", delta}}, nullptr))) return false;
            if (st.emitted_bytes == 0) st.trace("first SSE content sent");
            st.emitted_bytes = end;
        }
        if (!reason) return true;
        int n = st.completion_tokens();
        json usage = {{"prompt_tokens", st.prompt_tokens}, {"completion_tokens", n},
                      {"total_tokens", st.prompt_tokens + n}};
        if (!send(sse_chunk(st, json::object(), reason, &usage))) return false;
        st.trace(std::string("finish=") + reason + " completion_tokens=" + std::to_string(n) +
                 st.tps_str());
    } catch (const std::exception& e) {
        st.trace(std::string("stream error: ") + e.what());
        json err = {{"error", {{"message", e.what()}, {"type", "server_error"}}}};
        if (!send("data: " + err.dump() + "\n\n")) return false;
    }
    if (!send("data: [DONE]\n\n")) return false;
    sink.done();
    return true;
}

int main(int argc, char** argv) {
    ServerArgs args = parse_args(argc, argv);
    if (args.max_new_tokens <= 0) {
        fprintf(stderr, "[server] --max-tokens must be positive\n");
        return 1;
    }

    // ── Tokenizer：优先用 --tokenizer，否则自动找模型目录下的 tokenizer.json ──
    args.tokenizer_path = resolve_tokenizer_path(args);
    if (args.tokenizer_path.empty()) {
        fprintf(stderr, "[server] tokenizer.json not found; pass --tokenizer <path>\n");
        print_usage(argv[0]);
        return 1;
    }
    printf("[server] Loading tokenizer: %s\n", args.tokenizer_path.c_str());
    Qwen3Tokenizer tokenizer(args.tokenizer_path);
    printf("[server] Tokenizer loaded. vocab_size=%d\n", tokenizer.vocab_size());

    printf("[server] Loading model: %s (bf16)\n", args.model_path.c_str());
    auto model = std::make_shared<Qwen3Model>(args.model_path, args.config_path);
    model->to_cuda();
    auto workspace = std::make_shared<Qwen3Workspace>(model->config(), 1);
    std::mutex workspace_mutex;

    printf("[server] Model loaded. vocab_size=%lld hidden=%lld layers=%lld\n",
            static_cast<long long>(model->config().vocab_size),
            static_cast<long long>(model->config().hidden_size),
            static_cast<long long>(model->config().num_hidden_layers));

    // ── HTTP server ───────────────────────────────────────────────────────
    httplib::Server svr;

    // POST /v1/chat/completions
    svr.Post("/v1/chat/completions",
        [&](const httplib::Request& req, httplib::Response& res) {
            auto st = std::make_shared<Generation>();
            st->resp_id = make_id();
            st->trace("request received");
            json body;
            try {
                body = json::parse(req.body);
            } catch (const std::exception& e) {
                res.status = 400;
                res.set_content(json{{"error", json{
                    {"message", std::string("Invalid JSON: ") + e.what()},
                    {"type", "invalid_request_error"}}}}.dump(), "application/json");
                return;
            }

            if (!body.contains("messages") || !body["messages"].is_array()) {
                res.status = 400;
                res.set_content(json{{"error", json{
                    {"message", "Field 'messages' is required and must be an array"},
                    {"type", "invalid_request_error"}}}}.dump(), "application/json");
                return;
            }

            bool stream = body.value("stream", false);
            st->model_name = body.value("model", "qwen3");
            st->max_new_tokens = body.value("max_tokens", args.max_new_tokens);
            if (st->max_new_tokens <= 0 || st->max_new_tokens > 4096)
                st->max_new_tokens = args.max_new_tokens;
            st->model = model;
            st->workspace = workspace;
            st->workspace_mutex = &workspace_mutex;
            st->tokenizer = &tokenizer;
            st->trace(std::string("tokenize start stream=") + (stream ? "true" : "false") +
                      " max_tokens=" + std::to_string(st->max_new_tokens));
            st->ids = tokenizer.encode(build_prompt(body["messages"]));
            const int64_t prompt_size = static_cast<int64_t>(st->ids.size());
            const int64_t context_limit = model->config().max_position_embeddings;
            if (prompt_size == 0 || prompt_size > context_limit ||
                st->max_new_tokens > context_limit - prompt_size) {
                res.status = 400;
                res.set_content(json{{"error", json{
                    {"message", "Prompt must be non-empty and prompt tokens plus max_tokens must fit the model context"},
                    {"type", "invalid_request_error"}}}}.dump(), "application/json");
                return;
            }
            st->prompt_tokens = static_cast<int>(prompt_size);
            st->trace("prompt_tokens=" + std::to_string(st->prompt_tokens));

            if (stream) {
                st->created = std::chrono::duration_cast<std::chrono::seconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count();
                res.set_header("Cache-Control", "no-cache");
                res.set_header("X-Accel-Buffering", "no");
                res.set_chunked_content_provider("text/event-stream",
                    [st](size_t offset, httplib::DataSink& sink) {
                        return stream_step(*st, offset, sink);
                    });
                return;
            }

            try {
                const char* reason = nullptr;
                while (!reason) {
                    if (req.is_connection_closed()) {
                        st->trace("client disconnected");
                        return;
                    }
                    reason = st->step();
                }
                auto response = make_response(st->resp_id, st->model_name, st->text, reason,
                                              st->prompt_tokens, st->completion_tokens());
                res.set_content(response.dump(-1, ' ', false, json::error_handler_t::replace),
                                "application/json");
                st->trace(std::string("finish=") + reason +
                          " completion_tokens=" + std::to_string(st->completion_tokens()) +
                          st->tps_str());
            } catch (const std::exception& e) {
                st->trace(std::string("inference error: ") + e.what());
                res.status = 500;
                res.set_content(json{{"error", json{
                    {"message", std::string("Inference error: ") + e.what()},
                    {"type", "server_error"}}}}.dump(), "application/json");
            }
        });

    // GET /health
    svr.Get("/health", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(json{{"status", "ok"}}.dump(), "application/json");
    });

    // GET /v1/models
    svr.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        int64_t ts = static_cast<int64_t>(
            std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());
        res.set_content(json{
            {"object", "list"},
            {"data", json::array({json{
                {"id", "qwen3"}, {"object", "model"},
                {"created", ts}, {"owned_by", "local"}
            }})}
        }.dump(), "application/json");
    });

    printf("[server] Listening on %s:%d\n", args.host.c_str(), args.port);
    if (!svr.listen(args.host.c_str(), args.port)) {
        fprintf(stderr, "[server] Failed to listen on %s:%d (port already in use?)\n",
                args.host.c_str(), args.port);
        return 1;
    }
    return 0;
}
