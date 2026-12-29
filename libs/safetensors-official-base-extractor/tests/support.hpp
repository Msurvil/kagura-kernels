#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace fixture {
namespace fs = std::filesystem;
using Size = std::uint64_t;

struct Temp {
    fs::path root;

    Temp() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        for (int i = 0; i < 100; ++i) {
            root = fs::temp_directory_path() / ("base-extractor-" + std::to_string(stamp) + "-" + std::to_string(i));
            if (fs::create_directory(root)) return;
        }
        throw std::runtime_error("could not create temporary directory");
    }
    ~Temp() {
        std::error_code ignored;
        fs::remove_all(root, ignored);
    }
};

inline void write(const fs::path& path, const std::string& bytes) {
    std::ofstream f(path, std::ios::binary);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    f.close();
}

inline std::string prefix(std::string json) {
    while (json.size() % 8) json += ' ';
    std::string length;
    for (Size n = json.size(); length.size() < 8; n >>= 8) length += static_cast<char>(n & 255);
    return length + json;
}

// Generate a contiguous tensor larger than the I/O pool with no large allocations.
// The mixed shard has a skipped range before and after its retained tensor.
inline void large_model(const fs::path& dir, Size n) {
    fs::create_directories(dir);
    write(dir / "model.safetensors.index.json",
          R"({"weight_map":{"table":"a.safetensors","before":"b.safetensors","dense":"b.safetensors","after":"b.safetensors"}})");
    const auto size = std::to_string(n);
    const auto end = std::to_string(n + 7);
    std::string block(64 * 1024, 'x');
    for (std::size_t i = 0; i < block.size(); ++i) block[i] = static_cast<char>((i * 31) % 251);
    for (bool mixed : {false, true}) {
        std::ofstream out(dir / (mixed ? "b.safetensors" : "a.safetensors"), std::ios::binary);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        if (mixed) {
            out << prefix(R"({"before":{"dtype":"I8","shape":[7],"data_offsets":[0,7]},)"
                          R"("dense":{"dtype":"U8","shape":[)" + size + "],\"data_offsets\":[7," + end +
                          "]},\"after\":{\"dtype\":\"I8\",\"shape\":[1],\"data_offsets\":[" + end + "," +
                          std::to_string(n + 8) + "]}}") << "discard";
        } else {
            out << prefix(R"({"table":{"dtype":"U8","shape":[)" + size + "],\"data_offsets\":[0," + size + "]}}");
        }
        for (Size left = n; left;) {
            const Size take = left < block.size() ? left : block.size();
            out.write(block.data(), static_cast<std::streamsize>(take));
            left -= take;
        }
        if (mixed) out << '!';
        out.close();
    }
}
} // namespace fixture
