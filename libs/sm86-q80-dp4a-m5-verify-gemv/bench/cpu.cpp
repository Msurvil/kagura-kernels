#include "../support/data.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <vector>

int main() {
    using Clock = std::chrono::steady_clock;
    constexpr int n = sample::dimension;
    constexpr int blocks = n / q80::block_size;
    std::vector<q80::Block> weights(n * blocks), inputs(8 * blocks);
    std::vector<float> output(8 * n);
    sample::fill(weights, 123);
    sample::fill(inputs, 456);

    std::puts("CPU reference, K=N=5120, one warmup, median of five calls");
    std::puts("M     time_us    weight_GB/s        checksum");
    for (int m = 1; m <= 8; ++m) {
        const q80::Shape shape{m, n, n};
        if (!q80::reference(shape, weights, inputs, output)) return 1;
        std::array<double, 5> samples{};
        for (double& us : samples) {
            const auto start = Clock::now();
            if (!q80::reference(shape, weights, inputs, output)) return 1;
            us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        }
        std::sort(samples.begin(), samples.end());
        const double us = samples[samples.size() / 2];
        const double checksum = std::accumulate(output.begin(), output.begin() + m * n, 0.0);
        std::printf("%d %11.2f %14.3f %15.5f\n", m, us, sample::weight_gb_per_second(us), checksum);
    }
}
