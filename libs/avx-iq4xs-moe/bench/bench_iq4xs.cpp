// SPDX-License-Identifier: MIT
#include <avx_iq4xs_moe/iq4xs.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
using namespace iq4xs;
using Clock = std::chrono::steady_clock;
using Floats = std::vector<float>;

struct Weights {
    std::vector<BlockIQ4XS> blocks;
    MatrixView view;

    Weights(std::size_t rows, std::size_t cols, std::mt19937& rng)
        : blocks(rows * cols / QK_K),
          view{std::as_bytes(std::span(blocks)), rows, cols, cols / QK_K * sizeof(BlockIQ4XS)} {
        for (auto& b : blocks) {
            b.d = static_cast<std::uint16_t>(0x0400 | (rng() & 0x83ff));
            b.scales_h = static_cast<std::uint16_t>(rng());
            for (auto& v : b.scales_l) v = static_cast<std::uint8_t>(rng());
            for (auto& v : b.qs) v = static_cast<std::uint8_t>(rng());
        }
    }
};

double measure(ExpertView e, std::size_t m, Backend backend, const Floats& x,
               Floats& y, std::span<std::byte> scratch) {
    auto run = [&] {
        if (!forward(e, x, y, m, scratch, backend)) std::abort();
    };
    run();
    std::array<double, 7> samples{};
    for (auto& sample : samples) {
        const auto start = Clock::now();
        unsigned count = 0;
        double ms;
        do {
            run();
            ++count;
            ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        } while (ms < 5);
        sample = ms / count;
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void bench(std::size_t h, std::size_t i) {
    std::mt19937 rng(23);
    Weights gate(i, h, rng), up(i, h, rng), down(h, i, rng);
    const ExpertView expert{gate.view, up.view, down.view};
    const auto bytes = static_cast<double>(gate.view.bytes.size() + up.view.bytes.size()
                                            + down.view.bytes.size());
    for (std::size_t m : {1u, 4u, 5u, 8u}) {
        Floats x(h * m), reference(x.size()), y(x.size());
        for (auto& v : x) v = static_cast<float>(int(rng() % 2001) - 1000) / 1000.f;
        std::vector<std::byte> scratch(scratch_bytes(expert, m));
        double baseline = 0;
        for (auto backend : {Backend::Scalar, Backend::AVX2, Backend::AVXVNNI}) {
            if (!available(backend)) continue;
            const auto ms = measure(expert, m, backend, x, y, scratch);
            if (backend == Backend::Scalar) {
                baseline = ms;
                reference = y;
            }
            if (y != reference || !std::isfinite(y.front())) {
                std::fprintf(stderr, "Invalid %s result\n", backend_name(backend));
                std::exit(1);
            }
            std::printf("%5zu %5zu %2zu  %-9s %10.3f %9.2f %7.2fx\n", h, i, m, backend_name(backend),
                        ms, bytes / (1.e6 * ms), baseline / ms);
            std::fflush(stdout);
        }
    }
}
} // namespace

int main() {
    std::printf("Single thread, median of 7, auto = %s\n", backend_name(iq4xs::best_backend()));
    std::puts("    H     I  M  backend    ms/expert      GB/s  speedup");
    bench(2048, 1024);
    bench(5120, 2304);
}
