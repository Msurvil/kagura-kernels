#include <serve_sampler/sampler.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace serve_sampler;

struct Input {
    std::vector<float> logits;
    std::array<TokenId, 128> history{};

    explicit Input(std::size_t n) : logits(n) {
        std::mt19937 rng(12345);
        std::vector<TokenId> ids(n);
        std::iota(ids.begin(), ids.end(), TokenId{0});
        for (std::size_t i = n; i > 1; --i) {
            std::swap(ids[i - 1], ids[rng() % i]);
        }
        for (std::size_t rank = 0; rank < n; ++rank) {
            logits[ids[rank]] = static_cast<float>(6.0 - 1.15 * std::log(1.0 + rank));
        }
        for (auto& id : history) {
            id = ids[rng() % n];
        }
        history[0] = ids[0];
        history[1] = history[2] = ids[5];
    }
};

struct Timing {
    double microseconds;
    std::uint64_t checksum;
};

Timing measure(SamplerPipeline& pipeline, const Input& input, const Parameters& p,
               std::size_t iterations) {
    const auto history = p.temperature == 0 ? std::span<const TokenId>{}
                                             : std::span<const TokenId>{input.history};
    std::uint64_t checksum = 0;
    const auto start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < iterations; ++i) {
        const auto sample = pipeline.sample(input.logits, p, 12345 + i, history);
        if (sample.status != Status::ok) {
            std::abort();
        }
        checksum = checksum * 31 + sample.token;
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    return {std::chrono::duration<double, std::micro>(elapsed).count() / iterations, checksum};
}

void benchmark(const Input& input, const Parameters& p, const char* name) {
    const auto n = input.logits.size();
    SamplerPipeline scalar(n, Backend::scalar);
    SamplerPipeline exact(n, Backend::avx2);
    SamplerPipeline fast(n, Backend::avx2, Math::fast);
    std::array<SamplerPipeline*, 3> modes{&scalar, &exact, &fast};
    for (auto* mode : modes) {
        measure(*mode, input, p, 16);
    }

    constexpr std::size_t rounds = 9;
    const auto iterations = 32000000 / n;
    std::array<std::array<double, rounds>, 3> times{};
    std::array<std::uint64_t, 3> checksums{};
    for (std::size_t r = 0; r < rounds; ++r) {
        for (std::size_t m = 0; m < modes.size(); ++m) {
            const auto index = (m + r) % modes.size();
            const auto result = measure(*modes[index], input, p, iterations);
            times[index][r] = result.microseconds;
            checksums[index] = result.checksum;
        }
        if (checksums[0] != checksums[1] || checksums[0] != checksums[2]) {
            std::fprintf(stderr, "Sample mismatch for %s at V=%zu\n", name, n);
            std::exit(EXIT_FAILURE);
        }
    }
    for (auto& series : times) {
        std::sort(series.begin(), series.end());
    }
    const auto base = times[0][rounds / 2];
    const auto avx = times[1][rounds / 2];
    const auto fma = times[2][rounds / 2];
    std::printf("%6zu  %-6s %10.2f %10.2f %7.2fx %10.2f %7.2fx %12.0f %5zu\n",
                n, name, base, avx, base / avx, fma, base / fma, 1e6 / fma,
                fast.distribution().size());
}

} // namespace

int main() {
    if (!serve_sampler::avx2_available()) {
        std::fprintf(stderr, "Benchmark requires the AVX2/FMA backend.\n");
        return EXIT_FAILURE;
    }
    serve_sampler::Parameters greedy;
    greedy.temperature = 0;
    serve_sampler::Parameters full;
    full.repetition_penalty = 1.12f;
    full.frequency_penalty = 0.1f;
    full.presence_penalty = 0.2f;
    full.temperature = 0.85f;
    full.top_k = 64;
    full.top_p = 0.9;
    full.min_p = 0.018;
    std::puts("Median us/token, AVX2 exact and fast speedups relative to scalar");
    std::puts("     V  chain      scalar      exact    ratio       fast    ratio   fast tok/s  kept");
    for (auto n : {32768, 131072, 152064}) {
        const Input input(n);
        ::benchmark(input, greedy, "greedy");
        ::benchmark(input, full, "full");
    }
}
