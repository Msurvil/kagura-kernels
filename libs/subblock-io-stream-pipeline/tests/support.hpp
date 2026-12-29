// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <span>
#include <vector>

#define CHECK(condition) do { \
    if (!(condition)) { \
        std::fprintf(stderr, "Check failed at line %d: %s\n", __LINE__, #condition); \
        std::abort(); \
    } \
} while (false)

namespace test {
inline constexpr std::size_t kib = 1024;
inline constexpr std::size_t mib = kib * kib;

inline std::vector<std::byte> pattern(std::size_t length) {
    std::vector<std::byte> bytes(length);
    for (std::size_t i = 0; i < length; ++i) {
        bytes[i] = static_cast<std::byte>((i * 19 + i / 43 + i / 65537) % 251);
    }
    return bytes;
}

struct TestFile {
    std::filesystem::path path;
    TestFile(const char* filename, std::span<const std::byte> bytes) : path(filename) {
        CHECK(!std::filesystem::exists(path));
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        out.close();
        CHECK(out);
    }
    ~TestFile() { std::filesystem::remove(path); }
};
} // namespace test
