#pragma once

#include <ckpt/checkpoint.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <fstream>
#include <stdexcept>
#include <thread>

namespace test {

namespace fs = std::filesystem;
using namespace ckpt;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error( \
    std::string(__FILE__) + "(" + std::to_string(__LINE__) + ") " #expr); } while (false)

template<class F>
void rejects(F action) {
    try {
        action();
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("Expected a checkpoint error");
}

struct TempDir {
    fs::path path;
    TempDir() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        for (int i = 0; i < 100; ++i) {
            path = fs::temp_directory_path() /
                   ("ckpt-test-" + std::to_string(stamp) + "-" + std::to_string(i));
            if (fs::create_directory(path)) return;
        }
        throw std::runtime_error("Could not create test directory");
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

inline std::vector<std::byte> read(const fs::path& file) {
    std::ifstream stream(file, std::ios::binary | std::ios::ate);
    CHECK(stream && stream.tellg() >= 0);
    std::vector<std::byte> data(static_cast<std::size_t>(stream.tellg()));
    stream.seekg(0);
    CHECK(stream.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size())));
    return data;
}

inline void write(const fs::path& file, std::span<const std::byte> data) {
    std::ofstream stream(file, std::ios::binary | std::ios::trunc);
    CHECK(stream.write(reinterpret_cast<const char*>(data.data()),
                       static_cast<std::streamsize>(data.size())));
    stream.close();
    CHECK(stream);
}

inline SubmitResult submit(AsyncCheckpointSaver& saver, std::uint64_t step, std::uint64_t value) {
    const TensorView tensor{"model", DType::u64, {}, std::as_bytes(std::span(&value, 1))};
    return saver.submit_snapshot(step, {&tensor, 1});
}

inline void save(AsyncCheckpointSaver& saver, std::uint64_t step, std::uint64_t value) {
    CHECK(submit(saver, step, value) == SubmitResult::accepted);
    saver.flush();
}

inline void check_value(const Checkpoint& snapshot, std::uint64_t step, std::uint64_t value) {
    CHECK(snapshot.metadata.step == step);
    CHECK(snapshot.tensors.size() == 1);
    const auto& tensor = snapshot.tensors[0];
    CHECK(tensor.name == "model" && tensor.dtype == DType::u64 && tensor.shape.empty());
    CHECK(std::ranges::equal(tensor.bytes, std::as_bytes(std::span(&value, 1))));
}

} // namespace test
