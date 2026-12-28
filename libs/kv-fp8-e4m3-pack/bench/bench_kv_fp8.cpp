// SPDX-License-Identifier: MIT
#include "kv_fp8/kv_fp8.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace {
using namespace kv_fp8;
constexpr std::size_t dimension = 128;
using Head = std::array<float, dimension>;
using Clock = std::chrono::steady_clock;

template<class Pass>
double measure(std::size_t heads, Pass pass) {
    std::size_t repetitions = 1;
    auto batch = [&] {
        const auto start = Clock::now();
        for (std::size_t r = 0; r < repetitions; ++r) {
            pass();
            std::atomic_signal_fence(std::memory_order_seq_cst);
        }
        return std::chrono::duration<double, std::nano>(Clock::now() - start).count();
    };
    // Warm the working set and choose batches long enough to amortize clock reads.
    while (batch() < 5.0e6) repetitions *= 2;
    std::array<double, 7> samples{};
    for (auto& ns : samples) ns = batch() / static_cast<double>(heads * repetitions);
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void report(double ns, std::size_t bytes) {
    std::cout << std::setw(10) << ns << std::setw(10) << static_cast<double>(bytes) / ns;
}

template<std::size_t B>
void benchmark(std::size_t heads, Backend backend) {
    constexpr auto blocks = dimension / B;
    using Packed = std::array<Block<B>, blocks>;
    std::vector<Head> input(heads), decoded(heads);
    std::vector<Packed> keys(heads);
    std::vector<float> scores(heads);
    std::mt19937 rng(128);
    std::normal_distribution<float> gaussian;
    Head query{};
    for (auto& value : query) value = gaussian(rng);
    for (auto& head : input) {
        for (auto& value : head) value = gaussian(rng);
    }

    const double pack_ns = measure(heads, [&] {
        for (std::size_t i = 0; i < heads; ++i) {
            for (std::size_t j = 0; j < blocks; ++j) {
                pack_fp32_to_fp8_block(input[i].data() + j * B, keys[i][j], backend);
            }
        }
    });
    const double unpack_ns = measure(heads, [&] {
        for (std::size_t i = 0; i < heads; ++i) {
            for (std::size_t j = 0; j < blocks; ++j) {
                unpack_fp8_block_to_fp32(keys[i][j], decoded[i].data() + j * B, backend);
            }
        }
    });
    const double dot_ns = measure(heads, [&] {
        for (std::size_t i = 0; i < heads; ++i) {
            float score = 0;
            for (std::size_t j = 0; j < blocks; ++j) {
                score += dot_fp32_fp8_block(query.data() + j * B, keys[i][j], backend);
            }
            scores[i] = score;
        }
    });

    // Consume both outputs outside the timed loops.
    double checksum = 0;
    for (std::size_t i = 0; i < heads; ++i) checksum += scores[i] + decoded[i][i % dimension];
    std::cout << std::setw(8) << (backend == Backend::AVX2 ? "AVX2" : "Scalar")
              << std::setw(5) << B << std::setw(8) << heads;
    report(pack_ns, sizeof(Head) + sizeof(Packed));
    report(unpack_ns, sizeof(Head) + sizeof(Packed));
    report(dot_ns, sizeof(Packed));
    std::cout << std::setw(12) << checksum << '\n';
}
} // namespace

int main() {
    std::cout << "D=128, median of 7 batches, ns/head and decimal GB/s\n"
                 "Pack/unpack count FP32 + packed bytes. Dot counts packed keys (query reused).\n"
                 " backend    B   heads   pack ns      GB/s unpack ns      GB/s    dot ns      GB/s    checksum\n"
              << std::fixed << std::setprecision(2);
    for (auto backend : {Backend::Scalar, Backend::AVX2}) {
        if (selected_backend(backend) != backend) continue;
        for (std::size_t heads : {1024u, 8192u, 32768u}) {
            benchmark<32>(heads, backend);
            benchmark<64>(heads, backend);
        }
    }
}
