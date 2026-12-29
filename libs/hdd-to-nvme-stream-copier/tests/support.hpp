#pragma once

#include "streamcopy/copier.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace test {

using namespace streamcopy;
namespace fs = std::filesystem;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error( \
    std::string(__FILE__) + " line " + std::to_string(__LINE__) + " failed " #expr); } while (false)

template<class F>
void rejects(F&& run) {
    try {
        run();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("expected operation to fail");
}

struct Directory {
    fs::path path;
    explicit Directory(const char* name) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("streamcopy-" + std::string(name) + std::to_string(stamp));
        CHECK(fs::create_directory(path));
    }
    ~Directory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
    fs::path operator/(const char* leaf) const { return path / leaf; }
};

using Bytes = std::vector<std::byte>;

inline Bytes pattern(std::size_t count) {
    Bytes data(count);
    std::uint32_t x = 0x49bc91af;
    for (auto& b : data) {
        x = 1664525u * x + 1013904223u;
        b = std::byte(x >> 24);
    }
    return data;
}

inline Digest hash(std::span<const std::byte> data) {
    Sha256 state;
    state.update(data);
    return state.digest();
}

inline void store(const fs::path& path, const Bytes& data) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    if (!data.empty()) file.write(reinterpret_cast<const char*>(data.data()),
                                  static_cast<std::streamsize>(data.size()));
    file.close();
}

inline Bytes load(const fs::path& path) {
    Bytes data(static_cast<std::size_t>(fs::file_size(path)));
    std::ifstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    if (!data.empty()) file.read(reinterpret_cast<char*>(data.data()),
                                 static_cast<std::streamsize>(data.size()));
    return data;
}

inline Options settings() {
    Options options;
    options.buffer_size = 8191;
    options.checkpoint_bytes = 65539;
    return options;
}

inline bool pause(std::uint64_t, std::uint64_t, void*) { return false; }

} // namespace test
