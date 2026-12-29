// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>

namespace test_support {

inline std::byte byte_at(std::size_t index) {
    return static_cast<std::byte>((index * 37U + (index >> 8) * 17U + (index >> 16)) & 255U);
}

class TempFile {
public:
    explicit TempFile(std::size_t size) {
        const auto root = std::filesystem::temp_directory_path();
        std::random_device random;
        for (int attempt = 0; attempt < 16; ++attempt) {
            const auto dir = root / ("mmap-pager-" + std::to_string(random()));
            if (!std::filesystem::create_directory(dir)) continue;
            try {
                path_ = dir / "weights.bin";
                std::ofstream out(path_, std::ios::binary);
                out.exceptions(std::ios::failbit | std::ios::badbit);
                std::array<std::byte, 64 * 1024> buffer;
                for (std::size_t pos = 0; pos < size;) {
                    const auto bytes = std::min(buffer.size(), size - pos);
                    for (std::size_t i = 0; i < bytes; ++i) buffer[i] = byte_at(pos + i);
                    out.write(reinterpret_cast<const char*>(buffer.data()),
                              static_cast<std::streamsize>(bytes));
                    pos += bytes;
                }
                out.close();
                return;
            } catch (...) {
                std::error_code ignored;
                std::filesystem::remove_all(dir, ignored);
                throw;
            }
        }
        throw std::runtime_error("Unable to create temporary directory");
    }

    ~TempFile() {
        std::error_code ignored;
        std::filesystem::remove_all(path_.parent_path(), ignored);
    }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

} // namespace test_support
