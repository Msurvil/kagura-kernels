// SPDX-License-Identifier: MIT
#include <checksum/checksum.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

volatile std::uint64_t sink;

template<class Function>
double throughput(std::size_t bytes, Function hash) {
    using Clock = std::chrono::steady_clock;
    const auto run = [&](std::size_t repeats) {
        const auto start = Clock::now();
        for (std::size_t i = 0; i < repeats; ++i) {
            std::atomic_signal_fence(std::memory_order_seq_cst);
            sink = hash();
        }
        return std::chrono::duration<double>(Clock::now() - start).count();
    };

    // Warm the buffer and select batches long enough to amortize timer cost.
    std::size_t repeats = 1;
    while (run(repeats) < 0.025) {
        repeats *= 2;
    }
    std::array<double, 5> times{};
    for (double& seconds : times) {
        seconds = run(repeats);
    }
    std::sort(times.begin(), times.end());
    return static_cast<double>(bytes * repeats) / times[2] / 1.0e9;
}

template<class Function>
void column(bool supported, std::size_t n, Function hash) {
    std::cout << std::setw(15);
    if (supported) {
        std::cout << throughput(n, hash);
    } else {
        std::cout << "unavailable";
    }
}

} // namespace

int main() {
    using namespace checksum;
    const bool sse = Crc32cHasher().backend() == Crc32cBackend::SSE42;
    const bool avx = FastHash64().backend() == FastHashBackend::AVX2;
    std::vector<std::uint8_t> buffer(4 * 1024 * 1024);
    std::uint32_t x = 42;
    for (auto& byte : buffer) {
        x = 1664525u * x + 1013904223u;
        byte = static_cast<std::uint8_t>(x >> 24);
    }

    std::cout << "One-shot throughput in GB/s (median of 5 warm batches)\n"
              << std::setw(10) << "Buffer" << std::setw(15) << "CRC scalar"
              << std::setw(15) << "CRC SSE4.2" << std::setw(15) << "Fast scalar"
              << std::setw(15) << "Fast AVX2" << '\n' << std::fixed << std::setprecision(2);
    struct Case { std::size_t size; const char* label; };
    constexpr Case cases[] = {
        {64, "64 B"}, {4096, "4 KiB"}, {65536, "64 KiB"}, {4194304, "4 MiB"}
    };
    for (const auto item : cases) {
        const auto n = item.size;
        const auto* p = buffer.data();
        std::cout << std::setw(10) << item.label;
        column(true, n, [p, n] { return crc32c(p, n, Crc32cBackend::Scalar); });
        column(sse, n, [p, n] { return crc32c(p, n, Crc32cBackend::SSE42); });
        column(true, n, [p, n] { return fast_hash64(p, n, FastHashBackend::Scalar); });
        column(avx, n, [p, n] { return fast_hash64(p, n, FastHashBackend::AVX2); });
        std::cout << std::endl;
    }
}
