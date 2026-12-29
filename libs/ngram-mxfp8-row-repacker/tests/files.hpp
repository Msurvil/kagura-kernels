#pragma once

#include "test.hpp"

#include <chrono>
#include <fstream>

namespace test {
namespace fs = std::filesystem;

struct Directory {
    fs::path path;
    Directory() {
        const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
        for (int i = 0; i < 100; ++i) {
            path = fs::temp_directory_path() / ("mxr-test-" + std::to_string(nonce) +
                                                "-" + std::to_string(i));
            if (fs::create_directory(path)) return;
        }
        throw std::runtime_error("cannot create test directory");
    }
    fs::path operator/(const char* name) const { return path / name; }
    ~Directory() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

inline void save(const fs::path& path, Bytes bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    out.close();
}

inline Data load(const fs::path& path) {
    FileSource file(path);
    Data data(static_cast<std::size_t>(file.size()));
    file.read_at(0, data);
    return data;
}
} // namespace test
