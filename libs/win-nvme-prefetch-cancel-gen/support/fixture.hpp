#pragma once

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace support {

struct File {
    std::filesystem::path folder, path;
    std::vector<std::byte> data;

    File() : data(512 * 1024 + 79) {
        const auto root = std::filesystem::temp_directory_path();
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        for (unsigned i = 0; ; ++i) {
            folder = root / ("cancel_gen_" + std::to_string(stamp) + "_" + std::to_string(i));
            if (std::filesystem::create_directory(folder)) break;
        }
        path = folder / "input.bin";
        for (std::size_t i = 0; i < data.size(); ++i)
            data[i] = static_cast<std::byte>((i * 73 + i / 251 + i / 4093) & 255);
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        file.close();
        if (!file.good()) {
            cleanup();
            throw std::runtime_error("fixture write failed");
        }
    }
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    ~File() { cleanup(); }

private:
    void cleanup() noexcept {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
        std::filesystem::remove(folder, ignored);
    }
};

} // namespace support
