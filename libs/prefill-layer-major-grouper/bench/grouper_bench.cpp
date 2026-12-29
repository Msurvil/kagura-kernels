#include "prefill/planner.hpp"
#include "prefill/rows.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <type_traits>
#include <vector>

namespace {

constexpr std::uint32_t experts = 128;
constexpr std::uint32_t top_k = 6;
constexpr std::size_t width = 512;
constexpr std::size_t worker_count = 8;

void require_ok(prefill::Status status) {
    if (status != prefill::Status::ok) {
        std::fprintf(stderr, "Benchmark failed with status %d\n", static_cast<int>(status));
        std::exit(EXIT_FAILURE);
    }
}

template<class F>
double median_us(F operation) {
    using Clock = std::chrono::steady_clock;
    std::size_t iterations = 1;
    const auto batch = [&] {
        const auto start = Clock::now();
        for (std::size_t i = 0; i < iterations; ++i) {
            operation();
            std::atomic_signal_fence(std::memory_order_seq_cst);
        }
        return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    };
    // Warm the buffers and find a batch long enough to amortize clock reads.
    while (batch() < 4000.0) {
        iterations *= 2;
    }
    std::array<double, 9> samples{};
    for (auto& sample : samples) {
        sample = batch() / static_cast<double>(iterations);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void route(std::span<std::uint16_t> ids, std::span<float> weights, bool zipf) {
    std::mt19937 rng(2026);
    std::array<double, experts> cumulative{};
    double sum = 0;
    for (std::size_t e = 0; e < experts; ++e) {
        sum += zipf ? std::pow(1.0 + static_cast<double>(e), -1.2) : 1.0;
        cumulative[e] = sum;
    }
    for (std::size_t t = 0; t < ids.size(); t += top_k) {
        const auto start = ids.begin() + t;
        for (std::size_t k = 0; k < top_k; ++k) {
            std::uint16_t e;
            do {
                const auto draw = static_cast<double>(rng()) * 0x1p-32 * sum;
                const auto pos = std::upper_bound(cumulative.begin(), cumulative.end(), draw);
                e = static_cast<std::uint16_t>(pos - cumulative.begin());
            } while (std::find(start, start + k, e) != start + k);
            ids[t + k] = e;
            weights[t + k] = static_cast<float>(top_k - k) / (top_k * (top_k + 1) / 2);
        }
    }
}

struct Bandwidth {
    double gather;
    double scatter;
};

template<class T>
Bandwidth measure_rows(const prefill::Buckets& b) {
    std::vector<T> tokens(b.shape.tokens * width);
    std::vector<T> grouped(b.shape.routes() * width);
    std::vector<float> output(tokens.size());
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const float x = static_cast<float>(i % 127) / 64.0f - 1.0f;
        if constexpr (std::is_same_v<T, float>) {
            tokens[i] = x;
        } else {
            tokens[i] = prefill::BFloat16::from_float(x);
        }
    }
    const double gather_us = median_us([&] {
        require_ok(prefill::gather(b, width, tokens, grouped));
    });
    const double scatter_us = median_us([&] {
        require_ok(prefill::scatter_add(b, width, grouped, output));
    });
    // Count both sides of each copy and the FP32 read-modify-write per FMA.
    const double elements = static_cast<double>(grouped.size());
    return {elements * (2 * sizeof(T)) / (1000 * gather_us),
            elements * (sizeof(T) + 2 * sizeof(float)) / (1000 * scatter_us)};
}

void run_case(std::uint32_t tokens, bool zipf) {
    using Planner = prefill::LoadBalancedBucketPlanner;
    const prefill::Shape shape{tokens, experts, top_k};
    std::vector<std::uint16_t> ids(shape.routes()), indices(shape.routes());
    std::vector<float> weights(shape.routes()), gates(shape.routes());
    std::vector<std::uint8_t> ranks(shape.routes());
    std::array<std::uint32_t, experts + 1> offsets{};
    std::array<std::uint16_t, experts> active{};
    const prefill::BucketStorage storage{offsets, active, indices, gates, ranks};
    route(ids, weights, zipf);

    const auto group_us = median_us([&] {
        require_ok(prefill::group(shape, ids, weights, storage).status);
    });
    const auto [status, b] = prefill::group(shape, ids, weights, storage);
    require_ok(status);
    std::array<prefill::Worker, worker_count> workers{};
    std::array<prefill::Tile, Planner::max_tiles> tiles{};
    const auto imbalance = [&](prefill::Tiling mode) {
        const auto result = Planner::plan(b, workers, tiles, mode);
        require_ok(result.status);
        return result.plan.imbalance();
    };
    const auto whole = imbalance(prefill::Tiling::whole_experts);
    const auto balanced = imbalance(prefill::Tiling::balanced);
    const auto fp = measure_rows<float>(b);
    const auto bf = measure_rows<prefill::BFloat16>(b);
    std::printf("%-8s %5u %10.3f %8.3f %8.3f %10.2f %10.2f %10.2f %10.2f\n",
                zipf ? "Zipf" : "uniform", static_cast<unsigned>(tokens), group_us,
                whole, balanced, fp.gather, fp.scatter, bf.gather, bf.scatter);
}

} // namespace

int main() {
    std::printf("E=%u top_k=%u width=%zu workers=%zu kernel=%s  (bandwidth in GB/s)\n",
                static_cast<unsigned>(experts), static_cast<unsigned>(top_k), width,
                worker_count, prefill::avx2_fma_available() ? "AVX2/FMA" : "scalar");
    std::puts("routing      T   group_us    whole    split  gather_f32 scatter_f32 gather_bf16 scatter_bf16");
    for (const auto tokens : {64u, 512u, 2048u, 4096u}) {
        run_case(tokens, false);
        run_case(tokens, true);
    }
}
