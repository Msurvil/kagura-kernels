// SPDX-License-Identifier: MIT
#include <avx_iq1m/iq1m.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
using namespace avx_iq1m;
using Clock = std::chrono::steady_clock;

struct Mode { Backend backend; const char* name; };
constexpr Mode modes[]{{Backend::Scalar, "Scalar"}, {Backend::AVX2, "AVX2"},
                       {Backend::AVXVNNI, "AVX-VNNI"}};

void run(std::size_t h, std::size_t i) {
    std::mt19937 random(947);
    const auto count = h * i / QK_K;
    std::vector<BlockIQ1M> weights(3 * count);
    for (auto& block : weights) {
        for (auto& v : block.qs) v = static_cast<std::uint8_t>(random());
        for (auto& v : block.qh) v = static_cast<std::uint8_t>(random());
        const unsigned d = 0x1000 + random() % 1024;
        for (unsigned j = 0; j < 4; ++j) {
            block.scales[2*j] = static_cast<std::uint8_t>(random());
            block.scales[2*j+1] = static_cast<std::uint8_t>((random() & 15) | (((d >> (4*j)) & 15) << 4));
        }
    }
    const auto matrix = [&](std::size_t start, std::size_t rows, std::size_t cols) {
        return MatrixView{std::as_bytes(std::span(weights).subspan(start, count)),
                          rows, cols, cols / QK_K * sizeof(BlockIQ1M)};
    };
    const ExpertView e{matrix(0, i, h), matrix(count, i, h), matrix(count * 2, h, i)};
    const double bytes = static_cast<double>(weights.size() * sizeof(BlockIQ1M));
    for (std::size_t m : {1, 4, 5, 8}) {
        std::vector<float> input(m * h), output(m * h), reference;
        for (auto& v : input) v = std::uniform_real_distribution<float>(-1.f, 1.f)(random);
        std::vector<std::byte> scratch(scratch_bytes(e, m));
        double scalar_ms = 0;
        for (auto [backend, name] : modes) {
            if (!available(backend)) continue;
            const auto call = [&] {
                if (!forward(e, input, output, m, scratch, backend)) std::abort();
            };
            call();
            if (backend == Backend::Scalar) reference = output;
            if (output != reference || !std::isfinite(output.front())) std::abort();
            std::array<double, 5> samples{};
            for (auto& ms : samples) {
                const auto start = Clock::now();
                unsigned n = 0;
                do {
                    call();
                    ++n;
                    ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                } while (ms < 15.0);
                ms /= n;
            }
            std::sort(samples.begin(), samples.end());
            const double ms = samples[2];
            if (backend == Backend::Scalar) scalar_ms = ms;
            std::printf("%5zu %5zu %2zu  %-9s %10.3f %8.2f %7.2fx\n",
                        h, i, m, name, ms, bytes / ms / 1e6, scalar_ms / ms);
            std::fflush(stdout);
        }
    }
}
} // namespace

int main() {
    for (auto [backend, name] : modes)
        if (!available(backend)) std::printf("Skipping %s (unavailable)\n", name);
    std::puts("    H     I  M  backend    ms/expert     GB/s  speedup");
    run(2048, 1024);
    run(5120, 2304);
}
