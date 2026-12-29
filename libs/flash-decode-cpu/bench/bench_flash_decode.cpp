// SPDX-License-Identifier: MIT
#include "flash_decode.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

using namespace fdc;
using std::size_t;
using Clock = std::chrono::steady_clock;

constexpr size_t q_heads = 32, kv_heads = 8, dim = 128;

template<class T>
void measure(size_t length, KVType type, const char* label, Backend backend, double& checksum) {
    std::vector<float> q(q_heads * dim), output(q.size());
    std::vector<T> key(length * kv_heads * dim), value(key.size());

    std::uint32_t seed = 17;
    const auto random = [&] {
        seed = 1664525U * seed + 1013904223U;
        return seed;
    };
    const auto fp32 = [&] { return static_cast<float>(random() >> 8) * 0x1p-23f - 1.0f; };
    for (auto& x : q) x = fp32();
    for (auto* data : {&key, &value}) {
        for (auto& x : *data) {
            if constexpr (std::is_same_v<T, float>) {
                x = fp32();
            } else {
                const auto r = random();
                const auto magnitude = type == KVType::FP16 ? 0x2c00U + (r & 0xfffU)
                                                            : 0x3d80U + (r & 0x1ffU);
                x = static_cast<T>(((r >> 16) & 0x8000U) | magnitude);
            }
        }
    }

    const Params p{.seq_len = length, .n_q_heads = q_heads, .n_kv_heads = kv_heads,
                   .head_dim = dim, .kv_type = type, .query = q, .key = key.data(),
                   .value = value.data(), .backend = backend};
    const auto time_batch = [&](int iterations) {
        const auto start = Clock::now();
        for (int i = 0; i < iterations; ++i)
            if (flash_decode(p, output) != Status::Ok) std::exit(1);
        const auto elapsed = std::chrono::duration<double, std::micro>(Clock::now() - start);
        for (float x : output) checksum += x;
        return elapsed.count() / iterations;
    };

    const double warm_us = time_batch(2);
    const int batch = static_cast<int>(std::clamp(std::ceil(10000.0 / warm_us), 1.0, 64.0));
    std::array<double, 11> times{};
    for (auto& t : times) t = time_batch(batch);
    std::sort(times.begin(), times.end());
    const double us = times[times.size() / 2];
    const double bytes = static_cast<double>(2 * key.size() * sizeof(T));
    std::cout << std::setw(6) << label << std::setw(9) << length << std::fixed
              << std::setprecision(2) << std::setw(14) << us << std::setw(12)
              << bytes / (us * 1000.0) << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    const bool scalar = argc == 2 && std::string_view(argv[1]) == "--scalar";
    if (argc != 1 && !scalar) {
        std::cerr << "Usage: bench_flash_decode [--scalar]\n";
        return 1;
    }
    const auto backend = scalar ? Backend::Scalar : best_backend();
    std::cout << (backend == Backend::AVX2 ? "AVX2/FMA/F16C" : "Scalar")
              << ", 1 thread, contiguous, Q=32 KV=8 D=128\n"
                 "  type   length     median us        GB/s\n";
    double checksum = 0;
    for (const size_t length : {512U, 4096U, 16384U}) {
        measure<float>(length, KVType::FP32, "FP32", backend, checksum);
        measure<std::uint16_t>(length, KVType::FP16, "FP16", backend, checksum);
        measure<std::uint16_t>(length, KVType::BF16, "BF16", backend, checksum);
    }
    std::cout << "checksum " << checksum << '\n';
    return std::isfinite(checksum) ? 0 : 1;
}
