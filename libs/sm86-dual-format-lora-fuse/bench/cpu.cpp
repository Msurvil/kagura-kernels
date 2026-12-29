// SPDX-License-Identifier: MIT
#include "../tests/workload.hpp"

#include <chrono>
#include <cstdio>
#include <exception>
#include <numeric>

namespace {
using namespace workload;
using Clock = std::chrono::steady_clock;

void measure(Workload& w, Mask mask) {
    w.set_mask(mask);
    w.out = w.base;
    auto p = w.problem();
    const unsigned active = mask == Mask::all ? 6 : mask == Mask::mixed ? 3 : 0;
    const unsigned repeats = active == 0 ? 2000 : 1;
    std::array<double, 15> samples{};
    require(accumulate(p) == Status::ok, "warmup failed");
    for (double& us : samples) {
        const auto start = Clock::now();
        for (unsigned i = 0; i < repeats; ++i) {
            if (accumulate(p) != Status::ok) throw std::runtime_error("accumulation failed");
        }
        us = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / repeats;
    }
    std::sort(samples.begin(), samples.end());
    const double checksum = std::accumulate(w.out.begin(), w.out.end(), 0.0);
    std::printf("M=%u r=%2u active=%u/6 median_us=%9.3f checksum=%.6f\n", w.tokens, w.rank,
                active, samples[samples.size() / 2], checksum);
}
}  // namespace

int main() try {
    std::puts("CPU FP16 A/B, FP32 accumulation, includes validation");
    for (unsigned m : {1u, 8u}) {
        for (unsigned r : {16u, 32u, 64u}) {
            Workload w(m, r);
            for (Mask mask : masks) measure(w, mask);
        }
    }
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
