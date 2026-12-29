#pragma once

#include <split_reap/engine.hpp>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <semaphore>
#include <string>
#include <vector>

namespace test {

using namespace split_reap;
using namespace std::chrono_literals;

[[noreturn]] inline void fail(const char* expression, const char* file, int line) {
    std::fprintf(stderr, "%s(%d) check failed  %s\n", file, line, expression);
    std::abort();
}
#define CHECK(...) do { if (!(__VA_ARGS__)) test::fail(#__VA_ARGS__, __FILE__, __LINE__); } while (false)

inline std::vector<std::byte> pattern(std::size_t size) {
    std::vector<std::byte> data(size);
    for (std::size_t i = 0; i < size; ++i) {
        data[i] = static_cast<std::byte>((i * 37 + (i >> 8) * 13 + (i >> 17)) & 255U);
    }
    return data;
}

// Keep the first background read in service until the test opens the gate.
struct ReadGate {
    std::binary_semaphore entered{0};
    std::binary_semaphore proceed{0};

    SimulatedDevice device(std::span<const std::byte> data) {
        return {data, before_read, this};
    }

private:
    static std::error_code before_read(void* context, IoToken token) noexcept {
        if (token == IoToken{Lane::Background, 1}) {
            auto& gate = *static_cast<ReadGate*>(context);
            gate.entered.release();
            gate.proceed.acquire();
        }
        return {};
    }
};

class TestFile {
public:
    explicit TestFile(std::span<const std::byte> data) {
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto base = std::filesystem::temp_directory_path();
        for (unsigned i = 0; ; ++i) {
            directory_ = base / ("split-reap-" + std::to_string(now) + "-" + std::to_string(i));
            if (std::filesystem::create_directory(directory_)) {
                break;
            }
        }
        path = directory_ / "device.bin";
        std::ofstream out(path, std::ios::binary);
        if (!data.empty()) {
            out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        }
        out.close();
        CHECK(out);
    }

    ~TestFile() {
        std::error_code error;
        std::filesystem::remove(path, error);
        std::filesystem::remove(directory_, error);
    }

    TestFile(const TestFile&) = delete;
    TestFile& operator=(const TestFile&) = delete;
    std::filesystem::path path;

private:
    std::filesystem::path directory_;
};

inline IoCompletion receive(SplitReapIoEngine& engine, Lane lane) {
    auto result = lane == Lane::Foreground ? engine.reap_foreground(5s) : engine.reap_background(5s);
    CHECK(result && result->token.lane == lane);
    return *result;
}

inline void expect(SplitReapIoEngine& engine, Submission submission, std::size_t bytes) {
    CHECK(submission);
    const auto result = receive(engine, submission.token.lane);
    CHECK(result.token == submission.token && !result.error && result.bytes == bytes);
}

} // namespace test
