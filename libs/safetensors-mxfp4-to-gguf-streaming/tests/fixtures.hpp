#pragma once

#include "mxpack/repack.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <stdexcept>
#include <string>

namespace fixtures {
namespace fs = std::filesystem;
using u64 = std::uint64_t;
using u32 = std::uint32_t;
using namespace mxpack;

inline void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

struct Directory {
    fs::path path;
    explicit Directory(const std::string& label) {
        auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
        path = "fixture-" + label + "-" + std::to_string(tick);
        check(fs::create_directory(path), "failed to create fixture directory");
    }
    Directory(const Directory&) = delete;
    ~Directory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

inline unsigned char value(u64 offset, unsigned seed) {
    return static_cast<unsigned char>(offset * 13 + (offset >> 8) * 7 + seed);
}

inline void prefix(std::ostream& f, u64 n) {
    for (unsigned i = 0; i < 8; ++i) f.put(static_cast<char>(n >> (i * 8)));
}

struct Tensor {
    std::string name, dtype, dimensions;
    u64 bytes;
    unsigned seed;
};

inline std::string field(const Tensor& t, u64 begin) {
    return "\"" + t.name + "\":{\"data_offsets\":[" + std::to_string(begin) + "," +
           std::to_string(begin + t.bytes) + "],\"dtype\":\"" + t.dtype +
           "\",\"shape\":[" + t.dimensions + "]}";
}

inline void shard(const fs::path& file, const std::vector<Tensor>& tensors) {
    std::string header = R"({"__metadata__":{"format":"synthetic"})";
    u64 offset = 0;
    for (const auto& t : tensors) {
        header += "," + field(t, offset);
        offset += t.bytes;
    }
    header += "}";
    while (header.size() % 8) header += ' ';
    std::ofstream f(file, std::ios::binary);
    prefix(f, header.size());
    f << header;
    std::array<unsigned char, 65536> buf;
    for (const auto& t : tensors) {
        u64 pos = 0;
        while (pos < t.bytes) {
            auto n = std::min<u64>(buf.size(), t.bytes - pos);
            for (u64 i = 0; i < n; ++i) buf[i] = value(pos + i, t.seed);
            f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(n));
            pos += n;
        }
    }
    f.close();
    check(bool(f), "fixture write failed");
}

inline void generate(const fs::path& dir, const std::vector<Tensor>& a,
                     const std::vector<Tensor>& b) {
    std::ofstream index(dir / "model.safetensors.index.json");
    index << R"({"metadata":{"size":1.2e+2,"options":[true,false,null]},"weight_map":{)";
    bool first = true;
    auto emit = [&](const char* file, const auto& tensors) {
        shard(dir / file, tensors);
        for (const auto& t : tensors) {
            if (!first) index << ',';
            first = false;
            index << "\"" << t.name << "\":\"" << file << "\"";
        }
    };
    emit("a.safetensors", a);
    emit("b.safetensors", b);
    index << "}}";
    index.close();
    check(bool(index), "fixture index write failed");
}

inline Options indexed(const fs::path& dir, const std::string& file = "packed.gguf") {
    Options opts;
    opts.index = dir / "model.safetensors.index.json";
    opts.output = dir / file;
    return opts;
}

inline Options direct(const fs::path& dir, const std::string& file = "direct.gguf") {
    Options opts;
    opts.shards = {dir / "b.safetensors", dir / "a.safetensors"};
    opts.output = dir / file;
    return opts;
}

inline const std::string up = "model.layers.1.mlp.experts.up.weight";
inline const std::string gate = "model.layers.1.mlp.experts.gate.weight";
inline const std::string down = "model.layers.0.mlp.experts.2.down.weight";
inline const std::string dense = "model.layers.2.dense.weight";

inline void small_model(const fs::path& dir) {
    generate(dir, {
        {up + "_packed", "U8", "3,2,8048", 3 * 1006 * 16, 21},
        {gate + "_scale", "F8_E8M0", "3,1,7", 21, 83},
        {down, "F8_E4M3", "2,544", 34 * 32, 57},
        {dense + "_scale", "U8", "1,128", 128, 88},
        {"model.norm.weight", "BF16", "3", 6, 1}
    }, {
        {gate + "_packed", "I8", "3,1,112", 21 * 16, 15},
        {up + "_scale", "U8", "3,2,503", 3 * 1006, 99},
        {down + "_scale", "F8_E8M0FNU", "2,17", 34, 143},
        {dense, "F8_E5M2", "1,4096", 128 * 32, 42}
    });
}

inline void large_model(const fs::path& dir, u64 blocks_per_expert) {
    const auto n = std::to_string(blocks_per_expert);
    const auto weight_shape = "8,1," + std::to_string(16 * blocks_per_expert);
    const auto scale_shape = "8,1," + n;
    generate(dir, {
        {up + "_packed", "U8", weight_shape, 8 * blocks_per_expert * 16, 29},
        {gate + "_scale", "U8", scale_shape, 8 * blocks_per_expert, 47}
    }, {
        {gate + "_packed", "U8", weight_shape, 8 * blocks_per_expert * 16, 171},
        {up + "_scale", "U8", scale_shape, 8 * blocks_per_expert, 116}
    });
}

} // namespace fixtures
