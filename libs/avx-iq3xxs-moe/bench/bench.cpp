// SPDX-License-Identifier: MIT
#include "../drivers/fixture.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>

namespace {
using namespace iq3xxs;
using Clock = std::chrono::steady_clock;

void measure(std::size_t h, std::size_t i) {
    const fixture::Expert model(h, i, false);
    const auto& e = model.view;
    const double bytes = static_cast<double>(3 * h * i / QK_K * sizeof(BlockIQ3XXS));
    for (std::size_t m : {1, 4, 5, 8}) {
        const auto x = fixture::activations(m * h);
        std::vector<float> y(x.size());
        std::vector<std::byte> scratch(scratch_bytes(e, m));
        double scalar_ms = 0;
        for (Backend b : fixture::backends) {
            if (!available(b)) continue;
            auto run = [&] {
                if (!forward(e, m, x, y, scratch, b)) std::abort();
            };
            run();
            std::array<double, 7> samples{};
            for (double& sample : samples) {
                const auto start = Clock::now();
                run();
                sample = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            }
            std::sort(samples.begin(), samples.end());
            const double ms = samples[samples.size() / 2];
            if (b == Backend::Scalar) scalar_ms = ms;
            const double checksum = std::accumulate(y.begin(), y.end(), 0.0);
            std::printf("%5zu %5zu %2zu  %-9s %10.3f %8.3f %7.2fx %12.5f\n",
                        h, i, m, fixture::name(b), ms, bytes / (ms * 1e6), scalar_ms / ms, checksum);
            std::fflush(stdout);
        }
    }
}

} // namespace

int main() {
    std::puts("Single thread, median of 7 after warmup, packed weights counted once per expert");
    for (auto b : fixture::backends)
        if (!iq3xxs::available(b)) std::printf("%s unavailable\n", fixture::name(b));
    std::puts("    H     I  M  Backend    ms/expert     GB/s  speedup     checksum");
    measure(2048, 1024);
    measure(5120, 2304);
}
