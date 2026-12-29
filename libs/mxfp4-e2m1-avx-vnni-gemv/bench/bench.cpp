// SPDX-License-Identifier: MIT
#include "../support/fixture.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace {
using namespace fixture;

bool benchmark(std::size_t H, std::size_t I) {
    constexpr std::size_t MiB = 1024 * 1024;
    const auto bytes = 3 * H * I / block_size * sizeof(BlockMXFP4);
    const auto count = 128 * MiB / bytes + 2;
    Random rng{29065};
    std::vector<Expert> pool;
    pool.reserve(count);
    for (std::size_t i = 0; i < count; ++i) pool.emplace_back(H, I, rng);
    const auto x = rng.inputs(max_tokens * H);
    std::vector<float> reference(count * max_tokens * H), actual(reference.size());
    std::vector<std::byte> scratch(scratch_bytes(H, I));

    std::printf("\nH=%zu I=%zu  %zu experts  %.2f MiB of distinct packed weights\n",
                H, I, count, double(bytes * count) / MiB);
    std::puts(" M   backend    ms/expert     GB/s      min cosine    speedup");
    for (const std::size_t M : {1, 4, 5, 8}) {
        double baseline = 0;
        for (auto b : backends) {
            if (!supported(b)) {
                std::printf("%2zu   %-9s  unavailable on this CPU\n", M, name(b));
                continue;
            }
            auto outputs = std::span(b == Backend::Scalar ? reference : actual);
            const auto sweep = [&] {
                for (std::size_t j = 0; j < count; ++j) {
                    const auto y = outputs.subspan(j * M * H, M * H);
                    if (forward(pool[j].view(), M, {x, H}, {y, H}, scratch, b) != Status::ok)
                        std::abort();
                }
            };
            // Touch all pages first. Between two visits to each expert,
            // stream every other expert, even across timing boundaries.
            sweep();
            std::array<double, 3> times{};
            for (auto& ms : times) {
                const auto start = std::chrono::steady_clock::now();
                sweep();
                const auto elapsed = std::chrono::steady_clock::now() - start;
                ms = std::chrono::duration<double, std::milli>(elapsed).count() / double(count);
            }
            std::sort(times.begin(), times.end());
            const auto ms = times[1];
            if (b == Backend::Scalar) baseline = ms;
            double worst = 1.0;
            for (std::size_t j = 0; j < count * M; ++j) {
                const auto ref = std::span(reference).subspan(j * H, H);
                const auto score = cosine(ref, outputs.subspan(j * H, H));
                if (!std::isfinite(score)) return false;
                worst = std::min(worst, score);
            }
            std::printf("%2zu   %-9s %10.4f  %7.2f     %.9f    %6.2fx\n", M, name(b),
                        ms, double(bytes) / (ms * 1e6), worst, baseline / ms);
            std::fflush(stdout);
            if (worst < threshold(b)) return false;
        }
    }
    return true;
}
} // namespace

int main(int argc, char** argv) {
    if (argc > 2 || (argc == 2 && std::string_view(argv[1]) != "-j1")) {
        std::fputs("usage: bench_mxfp4_moe [-j1]\n", stderr);
        return 2;
    }
    std::puts("Single thread, median of 3 full sweeps, logical packed-weight GB/s");
    if (!benchmark(2048, 1024) || !benchmark(5120, 2304)) {
        std::fputs("Output accuracy check failed\n", stderr);
        return 1;
    }
}
