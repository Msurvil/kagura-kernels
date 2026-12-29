// SPDX-License-Identifier: MIT
#include <rope/rope.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <string_view>

namespace {
using namespace rope;
using Clock = std::chrono::steady_clock;
constexpr std::size_t heads = 32, dim = 128;

template <class Run>
double median_us(Run run) {
    const auto measure = [&](std::size_t iterations) {
        const auto start = Clock::now();
        for (std::size_t i = 0; i < iterations; ++i) {
            run();
        }
        return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    };
    std::size_t iterations = 1;
    while (measure(iterations) < 3000.0) {
        iterations *= 2;
    }
    std::array<double, 7> samples{};
    for (auto& sample : samples) {
        sample = measure(iterations) / static_cast<double>(iterations);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

template <class T>
double benchmark(std::string_view format, const Table& yarn, const Table& standard, Backend backend) {
    double checksum = 0;
    for (auto layout : {Layout::NeoX, Layout::GPTJ}) {
        for (std::size_t tokens : {1u, 16u, 128u}) {
            std::vector<Position> pos(tokens), t(tokens), h(tokens), w(tokens);
            for (std::size_t i = 0; i < tokens; ++i) {
                pos[i] = static_cast<Position>(1024 + i);
                t[i] = static_cast<Position>(1 + i / 64);
                h[i] = static_cast<Position>(3 + (i / 8) % 8);
                w[i] = static_cast<Position>(17 + i % 8);
            }
            std::mt19937 random(971);
            std::uniform_real_distribution<float> values(-1, 1);
            std::vector<T> data(tokens * heads * dim);
            const TensorView view{std::span{data}, heads, dim, layout};
            const auto active = backend == Backend::Auto ? best_backend(view) : backend;
            for (bool multimodal : {false, true}) {
                for (auto& x : data) {
                    x = static_cast<T>(values(random));
                }
                const double elapsed = median_us([&] {
                    if (multimodal) {
                        apply_mrope_3d(view, standard, {t, h, w}, {16, 24, 24}, backend);
                    } else {
                        apply_rope_1d(view, yarn, pos, backend);
                    }
                });
                for (const auto& x : data) {
                    checksum += static_cast<float>(x);
                }
                const double gb_s = static_cast<double>(2 * data.size() * sizeof(T)) / (elapsed * 1e3);
                std::cout << std::setw(8) << (active == Backend::AVX2 ? "AVX2" : "Scalar")
                          << std::setw(7) << format
                          << std::setw(7) << (layout == Layout::NeoX ? "NeoX" : "GPT-J")
                          << std::setw(10) << (multimodal ? "M-RoPE" : "YaRN")
                          << std::setw(5) << tokens << std::fixed << std::setprecision(3)
                          << std::setw(12) << elapsed << std::setprecision(2) << std::setw(10)
                          << gb_s << '\n';
            }
        }
    }
    return checksum;
}
} // namespace

int main(int argc, char** argv) {
    if (argc > 2 || (argc == 2 && std::string_view(argv[1]) != "--scalar")) {
        std::cerr << "Usage: bench_rope_variants [--scalar]\n";
        return 2;
    }
    const Backend backend = argc == 2 ? Backend::Scalar : Backend::Auto;
    // Keep unit amplitude for repeated in-place rotations.
    const Table yarn(Config{dim, Variant::YaRN, 10000.0, 8.0}, 2048);
    const Table standard(Config{dim}, 2048);
    std::cout << "32 heads, dim 128, median of 7 batches, read + write GB/s\n"
              << " backend format layout   variant    M     us/call      GB/s\n";
    double checksum = benchmark<float>("FP32", yarn, standard, backend);
    checksum += benchmark<fp16>("FP16", yarn, standard, backend);
    checksum += benchmark<bf16>("BF16", yarn, standard, backend);
    std::cout << "checksum " << checksum << '\n';
    return std::isfinite(checksum) ? 0 : 1;
}
