// src/loader.cc — load .safetensors weights into tinyllama::Tensor
//
// Uses third_party/safetensors-cpp (safetensors.hh, single-header).
// Strategy: mmap the file (zero-copy), then copy each tensor's raw bytes
// into a CPU Tensor, converting floating-point weights to BF16.

#define SAFETENSORS_CPP_IMPLEMENTATION
#include "safetensors.hh"

#include "tinyllama/loader.h"
#include "tinyllama/tensor.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <cstdint>

// 解析 *.safetensors.index.json（分片权重索引）
#include "json.hpp"

namespace tinyllama {

// ── dtype helpers ─────────────────────────────────────────────────────────────

static DType st_dtype_to_tinyllama(safetensors::dtype d) {
    switch (d) {
        case safetensors::dtype::kFLOAT32:
        case safetensors::dtype::kFLOAT16:
        case safetensors::dtype::kBFLOAT16: return DType::BFloat16;
        case safetensors::dtype::kINT32:   return DType::Int32;
        case safetensors::dtype::kINT64:   return DType::Int32;    // truncated
        default:
            throw std::runtime_error(
                "load_safetensors: unsupported dtype " +
                safetensors::get_dtype_str(d));
    }
}

// Read directly from the mapped shard: no full-size FP32 staging buffer.
template<class T>
static T read_scalar(const uint8_t* src, size_t i) {
    T value;
    std::memcpy(&value, src + i * sizeof(T), sizeof(T));
    return value;
}

static void copy_float_weights(Tensor& dst, const uint8_t* src, size_t n,
                               safetensors::dtype d) {
    using ST = safetensors::dtype;
    if (d == ST::kBFLOAT16) {
        std::memcpy(dst.data_ptr<void>(), src, n * sizeof(uint16_t));
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        float value = d == ST::kFLOAT16
            ? safetensors::fp16_to_float(read_scalar<uint16_t>(src, i))
            : read_scalar<float>(src, i);
        dst.data_ptr<uint16_t>()[i] = safetensors::float_to_bfloat16(value);
    }
}

static void copy_to_i32(int32_t* dst,
                        const uint8_t* src,
                        size_t n,
                        safetensors::dtype d) {
    switch (d) {
        case safetensors::dtype::kINT32:
            std::memcpy(dst, src, n * sizeof(int32_t));
            break;
        case safetensors::dtype::kINT64: {
            const int64_t* s64 = reinterpret_cast<const int64_t*>(src);
            for (size_t i = 0; i < n; ++i)
                dst[i] = static_cast<int32_t>(s64[i]);
            break;
        }
        default:
            break;
    }
}

// ── 分片解析 ──────────────────────────────────────────────────────────────────

namespace fs = std::filesystem;

static bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// 从 *.safetensors.index.json 的 weight_map 中提取分片文件列表（去重、排序），
// 路径相对于 index 文件所在目录。
static std::vector<std::string> shards_from_index(const std::string& index_path) {
    std::ifstream f(index_path);
    if (!f.is_open())
        throw std::runtime_error("load_safetensors: cannot open index: " + index_path);

    nlohmann::json j;
    try {
        f >> j;
    } catch (const std::exception& e) {
        throw std::runtime_error("load_safetensors: invalid index json: " +
                                 std::string(e.what()));
    }
    if (!j.contains("weight_map") || !j["weight_map"].is_object())
        throw std::runtime_error("load_safetensors: index missing weight_map: " +
                                 index_path);

    fs::path base = fs::path(index_path).parent_path();
    std::vector<std::string> shards;
    for (const auto& kv : j["weight_map"].items()) {
        std::string shard = kv.value().get<std::string>();
        std::string full  = (base / shard).string();
        if (std::find(shards.begin(), shards.end(), full) == shards.end())
            shards.push_back(full);
    }
    if (shards.empty())
        throw std::runtime_error("load_safetensors: empty weight_map: " + index_path);

    std::sort(shards.begin(), shards.end());
    return shards;
}

// 把 path 解析为要加载的 safetensors 文件列表。支持：
//   1. 单个 .safetensors 文件
//   2. *.safetensors.index.json 路径（HF 分片索引）
//   3. 模型目录：优先查找 *.safetensors.index.json；否则 model.safetensors；
//      否则加载目录下全部 *.safetensors 分片（按文件名排序）
static std::vector<std::string> resolve_safetensors_files(const std::string& path) {
    std::error_code ec;
    fs::path p(path);

    if (fs::is_regular_file(p, ec)) {
        std::string fn = p.filename().string();
        if (ends_with(fn, ".json")) {
            return shards_from_index(path);
        }
        return {path};
    }

    if (fs::is_directory(p, ec)) {
        // 1) index json
        for (const auto& entry : fs::directory_iterator(p, ec)) {
            if (!entry.is_regular_file()) continue;
            std::string fn = entry.path().filename().string();
            if (ends_with(fn, ".safetensors.index.json"))
                return shards_from_index(entry.path().string());
        }
        // 2) 单文件 model.safetensors
        fs::path single = p / "model.safetensors";
        if (fs::is_regular_file(single, ec))
            return {single.string()};
        // 3) 目录下全部 *.safetensors
        std::vector<std::string> files;
        for (const auto& entry : fs::directory_iterator(p, ec)) {
            if (!entry.is_regular_file()) continue;
            if (ends_with(entry.path().string(), ".safetensors"))
                files.push_back(entry.path().string());
        }
        std::sort(files.begin(), files.end());
        if (!files.empty())
            return files;
        throw std::runtime_error("load_safetensors: no *.safetensors in directory: " + path);
    }

    throw std::runtime_error("load_safetensors: path not found: " + path);
}

// 加载单个 safetensors 文件，结果合并进 result
static void load_file_into(const std::string& path,
                           std::unordered_map<std::string, Tensor>& result) {
    safetensors::safetensors_t st;
    std::string warn, err;

    bool ok = safetensors::mmap_from_file(path, &st, &warn, &err);
    if (!ok)
        throw std::runtime_error("load_safetensors: " + path + ": " + err);

    if (!safetensors::validate_data_offsets(st, err))
        throw std::runtime_error("load_safetensors: invalid offsets: " + err);

    const uint8_t* databuf = st.mmaped ? st.databuffer_addr
                                       : st.storage.data();

    result.reserve(result.size() + st.tensors.size());

    for (size_t i = 0; i < st.tensors.size(); ++i) {
        std::string name;
        safetensors::tensor_t ti;
        // ordered_dict::keys()[i] gives the key; use at() to get value
        name = st.tensors.keys()[i];
        st.tensors.at(i, &ti);

        // Build shape
        std::vector<int64_t> shape;
        shape.reserve(ti.shape.size());
        for (auto s : ti.shape) shape.push_back(static_cast<int64_t>(s));

        size_t n = safetensors::get_shape_size(ti);
        const uint8_t* raw = databuf + ti.data_offsets[0];

        DType out_dtype = st_dtype_to_tinyllama(ti.dtype);
        Tensor t(shape, out_dtype, Device::CPU);

        if (out_dtype != DType::Int32) {
            copy_float_weights(t, raw, n, ti.dtype);
        } else {  // Int32
            copy_to_i32(t.data_ptr<int32_t>(), raw, n, ti.dtype);
        }

        auto [it, inserted] = result.emplace(std::move(name), std::move(t));
        if (!inserted)
            throw std::runtime_error("load_safetensors: duplicate tensor '" +
                                     it->first + "' while loading " + path);
    }
}

// ── public API ────────────────────────────────────────────────────────────────

std::unordered_map<std::string, Tensor>
load_safetensors(const std::string& path) {
    std::vector<std::string> files = resolve_safetensors_files(path);
    std::unordered_map<std::string, Tensor> result;
    for (const auto& f : files)
        load_file_into(f, result);
    return result;
}

}  // namespace tinyllama
