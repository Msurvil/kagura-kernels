#pragma once

#include "check.hpp"
#include "trs/checkpoint.hpp"

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace test {

struct Directory {
    std::filesystem::path root;
    explicit Directory(const char* name) {
        for (int attempt = 0; attempt < 100; ++attempt) {
            root = std::string(name) + "-" + std::to_string(attempt);
            if (std::filesystem::create_directory(root)) {
                return;
            }
        }
        throw std::runtime_error("cannot create test directory");
    }
    ~Directory() {
        std::error_code ec;
        std::filesystem::remove_all(root, ec);
    }
};

using Bytes = std::vector<std::byte>;

inline Bytes read_bytes(const std::filesystem::path& path) {
    Bytes bytes(static_cast<std::size_t>(std::filesystem::file_size(path)));
    std::ifstream input(path, std::ios::binary);
    input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    CHECK(input);
    return bytes;
}

inline void overwrite(const std::filesystem::path& path, std::span<const std::byte> bytes) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!bytes.empty()) {
        output.write(reinterpret_cast<const char*>(bytes.data()),
                     static_cast<std::streamsize>(bytes.size()));
    }
    output.close();
    CHECK(output);
}

inline trs::TrainingState sample_state() {
    trs::TrainingState s;
    s.step = 0x8877665544332211ULL;
    s.epoch = 91;
    s.tokens_seen = 98765432109876ULL;
    s.rng_state = 0xdef0123456789abcULL;
    s.ema_loss = -0.0;
    s.best_val_loss = 1.2345678912345678;
    s.lr_state = {{trs::Schedule::WSD, 12, 488, 2.5e-4, 2e-6, 0.55, trs::Tail::Exponential, 7}, 404};
    trs::GradClipTracker tracker({2.5, 1e-12, 0.9, 3, 211, true});
    for (int i = 1; i <= 543; ++i) {
        tracker.observe(i % 13 == 0 ? 34.0 : 1.0 + i % 4);
    }
    s.grad_stats = tracker.state();
    return s;
}

} // namespace test
