#pragma once

#include "support.hpp"

#include <array>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>

namespace test_support {

class TempFile {
    std::filesystem::path directory_;

public:
    static constexpr std::size_t length = 128 * 1024;
    std::filesystem::path path;

    TempFile() {
        std::random_device random;
        for (int attempt = 0; ; ++attempt) {
            CHECK(attempt < 16);
            directory_ = std::filesystem::temp_directory_path() /
                         ("safe-io-" + std::to_string(random()));
            if (std::filesystem::create_directory(directory_)) {
                break;
            }
        }
        path = directory_ / "reads.bin";
        std::array<unsigned char, length> data{};
        for (std::size_t i = 0; i < data.size(); ++i) {
            data[i] = static_cast<unsigned char>(i & 255);
        }
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>(data.data()), data.size());
        file.close();
        CHECK(file.good());
    }

    ~TempFile() {
        CHECK(std::filesystem::remove(path));
        CHECK(std::filesystem::remove(directory_));
    }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;
};

} // namespace test_support
