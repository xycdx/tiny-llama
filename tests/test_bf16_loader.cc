// Self-contained loader test: no model download or GPU required.
#include "tinyllama/loader.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>

using namespace tinyllama;
namespace fs = std::filesystem;

static void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

int main() try {
    auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    auto dir = fs::temp_directory_path() / ("tinyllama-loader-" + std::to_string(stamp));
    require(fs::create_directory(dir), "could not create temporary directory");
    struct Cleanup {
        fs::path dir;
        ~Cleanup() { std::error_code ec; fs::remove_all(dir, ec); }
    } cleanup{dir};
    std::string header = R"({
        "bf":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},
        "fp16":{"dtype":"F16","shape":[2],"data_offsets":[4,8]},
        "fp32":{"dtype":"F32","shape":[2],"data_offsets":[8,16]},
        "ids":{"dtype":"I32","shape":[1],"data_offsets":[16,20]}})";
    while (header.size() % 8) header += ' ';
    uint64_t size = header.size();
    uint16_t bf[] = {0x3f80, 0xc020}, fp16[] = {0x3800, 0xc000};
    float fp32[] = {1.00390625f, 1.01171875f};  // halfway: round down, then up
    int32_t id = 42;
    std::ofstream file(dir / "model.safetensors", std::ios::binary);
    auto write = [&](const auto& value) {
        file.write(reinterpret_cast<const char*>(&value), sizeof(value));
    };
    write(size);
    file << header;
    write(bf); write(fp16); write(fp32); write(id);
    file.close();
    require(file.good(), "could not write safetensors fixture");

    auto weights = load_safetensors(dir.string());
    auto check = [&](const char* key, uint16_t a, uint16_t b) {
        const Tensor& t = weights.at(key);
        require(t.dtype() == DType::BFloat16 && dtype_size(t.dtype()) == 2, key);
        require(t.data_ptr<uint16_t>()[0] == a && t.data_ptr<uint16_t>()[1] == b, key);
    };
    check("bf", bf[0], bf[1]);
    check("fp16", 0x3f00, 0xc000);
    check("fp32", 0x3f80, 0x3f82);
    require(weights.at("ids").dtype() == DType::Int32 &&
            weights.at("ids").data_ptr<int32_t>()[0] == id, "integer tensor changed");

    std::cout << "[PASS] BF16 loading, rounding and integer preservation\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << '\n';
    return 1;
}
