#include "prefill/lse_merge.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

constexpr std::size_t heads = 32;
constexpr std::size_t dim = 128;
constexpr std::size_t samples = 7;
using Clock = std::chrono::steady_clock;
using prefill::Backend;
using prefill::Reduction;

struct Batch {
    std::size_t k;
    std::vector<float> data;
    std::vector<prefill::Split> parts;
    std::array<float, heads * dim> output{};

    explicit Batch(std::size_t count) : k(count), data(heads * k * dim), parts(heads * k) {
        std::mt19937 rng(12345);
        const auto unit = [&rng]() { return static_cast<float>(rng() >> 8) * 0x1p-24f; };
        for (auto& x : data) {
            x = 2 * unit() - 1;
        }
        for (std::size_t i = 0; i < parts.size(); ++i) {
            parts[i] = {std::span{data}.subspan(i * dim, dim), {8 * unit() - 4, 1 + 7 * unit()}};
        }
    }

    void run(Reduction order, Backend backend) {
        for (std::size_t h = 0; h < heads; ++h) {
            const auto splits = std::span{parts}.subspan(h * k, k);
            const auto out = std::span{output}.subspan(h * dim, dim);
            if (!prefill::merge(splits, out, order, backend)) {
                std::abort();
            }
        }
    }
};

double measure(Batch& batch, Reduction order, Backend backend, double& checksum) {
    const auto timed = [&](std::size_t repeats) {
        const auto start = Clock::now();
        for (std::size_t j = 0; j < repeats; ++j) {
            batch.run(order, backend);
        }
        const auto stop = Clock::now();
        for (const float value : batch.output) {
            checksum += value;
        }
        return std::chrono::duration<double, std::nano>(stop - start).count();
    };

    std::size_t repeats = 1;
    while (timed(repeats) < 2'000'000.0) {
        repeats *= 2;
    }
    std::array<double, samples> times{};
    for (auto& t : times) {
        t = timed(repeats) / static_cast<double>(repeats * heads);
    }
    std::sort(times.begin(), times.end());
    return times[samples / 2];
}

} // namespace

int main() {
    const bool have_avx2 = prefill::avx2_fma_available();
    std::printf("FP32  heads=%zu  dim=%zu  median of %zu samples  seed=12345\n", heads, dim, samples);
    std::puts("order        K   scalar ns/head   GB/s    AVX2 ns/head   GB/s   speedup");
    double checksum = 0;
    for (std::size_t k = 2; k <= 32; ++k) {
        Batch batch(k);
        // Logical traffic counts K normalized vectors and statistics, then one output.
        const double bytes = static_cast<double>(k * (dim * sizeof(float) + sizeof(prefill::Stats))
                                                  + dim * sizeof(float));
        for (const auto order : {Reduction::sequential, Reduction::pairwise}) {
            batch.run(order, Backend::scalar);
            if (have_avx2) {
                const auto ref = batch.output;
                batch.run(order, Backend::avx2_fma);
                for (std::size_t i = 0; i < ref.size(); ++i) {
                    if (!(std::abs(batch.output[i] - ref[i]) <= 1e-6f)) {
                        std::fprintf(stderr, "Parity check failed at K=%zu index=%zu\n", k, i);
                        return 1;
                    }
                }
            }
            const double scalar = measure(batch, order, Backend::scalar, checksum);
            const char* label = order == Reduction::sequential ? "sequential" : "pairwise";
            std::printf("%-11s %2zu %14.1f %7.2f", label, k, scalar, bytes / scalar);
            if (have_avx2) {
                const double avx = measure(batch, order, Backend::avx2_fma, checksum);
                std::printf(" %14.1f %7.2f %7.2fx\n", avx, bytes / avx, scalar / avx);
            } else {
                std::puts("    unavailable");
            }
        }
    }
    std::printf("checksum %.9g\n", checksum);
}
