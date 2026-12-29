#include <qhr/hadamard.hpp>

#include "outlier_data.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <cstdio>
#include <numeric>

namespace {

struct Timing {
    double ns;
    double gbps;
    double checksum;
};

Timing measure_forward(const qhr::Plan<float>& plan, const std::vector<float>& input) {
    using Clock = std::chrono::steady_clock;
    const std::size_t iterations = (std::size_t{1} << 23) / input.size();
    auto row = input;
    for (int i = 0; i < 32; ++i) {
        plan.forward(row);
    }

    std::array<double, 9> samples{};
    double checksum = 0;
    for (auto& ns : samples) {
        row = input;
        const auto start = Clock::now();
        for (std::size_t i = 0; i < iterations; ++i) {
            plan.forward(row);
        }
        const auto stop = Clock::now();
        ns = std::chrono::duration<double, std::nano>(stop - start).count() / iterations;
        checksum += std::accumulate(row.begin(), row.end(), 0.0);
    }
    std::sort(samples.begin(), samples.end());
    const auto median = samples[samples.size() / 2];
    const double bytes = 2.0 * sizeof(float) * input.size();
    return {median, bytes / median, checksum};
}

} // namespace

int main() {
    const bool simd = qhr::avx2_available();
    std::puts("Seeded FP32 forward, one warm row, median of 9 trials, GB/s counts input + output");
    std::puts("    D  block    scalar ns/row   GB/s    AVX2 ns/row   GB/s   speedup    crest before -> after (ratio)");
    double checksum = 0;
    for (std::size_t n : {64, 128, 256, 1024, 4096, 5120}) {
        const auto block = std::has_single_bit(n) ? n : 128;
        const auto input = outliers::make_row(n);
        const qhr::Plan<float> scalar(n, block, outliers::rotation_seed, qhr::Backend::scalar);
        const auto baseline = ::measure_forward(scalar, input);
        checksum += baseline.checksum;
        std::printf("%5zu  %5zu    %13.2f %6.2f", n, block, baseline.ns, baseline.gbps);
        if (simd) {
            const qhr::Plan<float> avx(n, block, outliers::rotation_seed, qhr::Backend::avx2);
            const auto fast = ::measure_forward(avx, input);
            if (fast.checksum != baseline.checksum) {
                std::fprintf(stderr, "\nChecksum mismatch at D=%zu\n", n);
                return 1;
            }
            std::printf("    %11.2f %6.2f   %6.2fx", fast.ns, fast.gbps, baseline.ns / fast.ns);
        } else {
            std::printf("            n/a    n/a       n/a");
        }
        auto output = input;
        scalar.forward(output);
        const auto before = outliers::measure(input);
        const auto after = outliers::measure(output);
        std::printf("          %5.2f -> %5.2f (%5.2fx)\n",
                    before.crest, after.crest, before.crest / after.crest);
    }
    std::printf("Checksum %.9g\n", checksum);
}
