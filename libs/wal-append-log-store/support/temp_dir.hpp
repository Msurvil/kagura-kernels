#pragma once

#include <chrono>
#include <filesystem>
#include <stdexcept>
#include <string>

class TempDir {
public:
    TempDir() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        for (int n = 0; n < 100; ++n) {
            path = "wal-tmp-" + std::to_string(stamp) + "-" + std::to_string(n);
            if (std::filesystem::create_directory(path)) {
                return;
            }
        }
        throw std::runtime_error("cannot create scratch directory");
    }

    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }

    std::filesystem::path path;
};
