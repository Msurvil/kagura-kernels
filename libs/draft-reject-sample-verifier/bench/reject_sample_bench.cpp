#include "draft_reject/sampler.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <stdexcept>

namespace dr = draft_reject;

namespace {

struct Measurement {
    double us;
    std::uint64_t checksum;
};

Measurement measure(dr::Sampler& sampler, std::span<const dr::Distribution> draft,
                    std::span<const dr::Distribution> target, dr::Token token,
                    std::size_t iterations) {
    using Clock = std::chrono::steady_clock;
    std::mt19937_64 engine(810);
    const std::array proposals{token};
    std::uint64_t checksum = 0;
    std::size_t accepted = 0;
    const auto run = [&] {
        const auto result = sampler.verify(proposals, draft, target, engine);
        checksum = checksum * 31 + result.bonus;
        accepted += result.accepted;
    };
    for (int i = 0; i < 16; ++i) {
        run();
    }
    std::array<double, 9> timings{};
    for (double& timing : timings) {
        const auto start = Clock::now();
        for (std::size_t i = 0; i < iterations; ++i) {
            run();
        }
        const std::chrono::duration<double, std::micro> elapsed = Clock::now() - start;
        timing = elapsed.count() / static_cast<double>(iterations);
    }
    if (accepted != (token == 0 ? 0 : 16 + timings.size() * iterations)) {
        throw std::runtime_error("benchmark did not exercise the selected path");
    }
    std::sort(timings.begin(), timings.end());
    return {timings[timings.size() / 2], checksum};
}

void benchmark(std::size_t n) {
    std::mt19937_64 engine(704);
    std::vector<double> p(n), q(n);
    for (std::size_t i = 0; i < n; ++i) {
        p[i] = dr::uniform01(engine);
        q[i] = dr::uniform01(engine);
    }
    p[0] = 0.0;
    q[0] = static_cast<double>(n) / 8.0;
    p[1] = static_cast<double>(n) / 4.0;
    q[1] = static_cast<double>(n) / 8.0;
    const std::array target{dr::Distribution(p), dr::Distribution(p)};
    const std::array draft{dr::Distribution(q)};
    dr::Sampler scalar(n, dr::Backend::scalar);
    dr::Sampler automatic(n);
    const std::size_t iterations = (1u << 23) / n;
    for (dr::Token token : {0u, 1u}) {
        const auto ref = measure(scalar, draft, target, token, iterations);
        std::printf("%6zu  %-6s  %5zu  %10.3f  %10.0f", n, token ? "accept" : "reject",
                    iterations, ref.us, 1e6 / ref.us);
        if (automatic.backend() == dr::Backend::avx2) {
            const auto simd = measure(automatic, draft, target, token, iterations);
            if (simd.checksum != ref.checksum) {
                throw std::runtime_error("scalar and AVX2 checksums differ");
            }
            std::printf("  %10.3f  %10.0f  %6.2fx", simd.us, 1e6 / simd.us, ref.us / simd.us);
        } else {
            std::printf("         n/a         n/a      n/a");
        }
        std::printf("  %016llx\n", static_cast<unsigned long long>(ref.checksum));
    }
}

} // namespace

int main() {
    std::puts("K=1, median of 9 batches, latency in us/step, throughput in steps/s");
    std::puts("     V  path     batch   scalar us     steps/s     AVX2 us     steps/s  speedup  checksum");
    for (std::size_t n : {32768, 65536, 131072}) {
        benchmark(n);
    }
}
