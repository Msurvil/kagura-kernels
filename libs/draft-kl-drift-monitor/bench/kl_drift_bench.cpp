#include "draft_kl/guard.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>

namespace {

constexpr std::size_t rounds = 100000;
constexpr std::size_t trials = 5;
constexpr std::size_t pool = 16;

template<class Input, class Measure>
void run(const char* name, const std::array<Input, pool>& data, Measure measure) {
    using Clock = std::chrono::steady_clock;
    draft_kl::DriftGuard guard;
    for (std::size_t i = 0; i < 2048; ++i) {
        guard.update(measure(data[i % pool]));
    }
    std::array<double, trials> times{};
    double checksum = 0.0;
    for (double& ns : times) {
        guard.reset();
        const auto begin = Clock::now();
        for (std::size_t i = 0; i < rounds; ++i) {
            guard.update(measure(data[i % pool]));
        }
        const auto end = Clock::now();
        ns = std::chrono::duration<double, std::nano>(end - begin).count() / rounds;
        const auto summary = guard.monitor().lifetime();
        if (summary.count != rounds || guard.last_trigger() != draft_kl::Trigger::None) {
            std::fprintf(stderr, "Unexpected fallback during %s\n", name);
            std::exit(EXIT_FAILURE);
        }
        checksum += summary.mean_kl + summary.mean_jsd + summary.top1_rate + guard.monitor().ewma_kl();
    }
    std::sort(times.begin(), times.end());
    const double median = times[trials / 2];
    std::printf("%-18s %12.2f %15.0f %14.8f\n", name, median, 1e9 / median, checksum);
}

template<std::size_t N>
struct Dense {
    std::array<double, N> p, q;
};

template<std::size_t N>
Dense<N> generate(std::mt19937& rng) {
    Dense<N> pair{};
    for (std::size_t i = 0; i < N; ++i) {
        pair.p[i] = 1.0 + static_cast<double>(rng() % 1000);
        pair.q[i] = pair.p[i] * (0.7 + static_cast<double>(rng() % 601) / 1000.0);
    }
    const double ps = std::accumulate(pair.p.begin(), pair.p.end(), 0.0);
    const double qs = std::accumulate(pair.q.begin(), pair.q.end(), 0.0);
    for (std::size_t i = 0; i < N; ++i) {
        pair.p[i] /= ps;
        pair.q[i] /= qs;
    }
    return pair;
}

template<std::size_t N>
void dense_case(const char* name) {
    std::mt19937 rng(1267);
    std::array<Dense<N>, pool> data{};
    for (auto& pair : data) {
        pair = generate<N>(rng);
    }
    run(name, data, [](const auto& pair) { return draft_kl::measure_dense(pair.p, pair.q); });
}

template<std::size_t K>
void sparse_case(const char* name) {
    struct Sparse {
        std::array<draft_kl::TokenProbability, K> p, q;
    };
    std::mt19937 rng(1267), permutation(832);
    std::array<Sparse, pool> data{};
    for (auto& pair : data) {
        const auto dense = generate<K>(rng);
        for (std::size_t i = 0; i < K; ++i) {
            const auto id = static_cast<std::uint32_t>(i * 31);
            pair.p[i] = {id, dense.p[i]};
            pair.q[i] = {id, dense.q[i]};
            std::swap(pair.p[i], pair.p[permutation() % (i + 1)]);
            std::swap(pair.q[i], pair.q[permutation() % (i + 1)]);
        }
    }
    run(name, data, [](const auto& pair) { return draft_kl::measure_top_k(pair.p, pair.q); });
}

}  // namespace

int main() {
    std::printf("Median of %zu trials, %zu rounds each\n", trials, rounds);
    std::printf("%-18s %12s %15s %14s\n", "input", "ns/round", "rounds/s", "checksum");
    std::array<draft_kl::Metrics, pool> precomputed{};
    std::mt19937 rng(1267);
    for (auto& measurement : precomputed) {
        const auto pair = generate<64>(rng);
        measurement = draft_kl::measure_dense(pair.p, pair.q);
    }
    run("precomputed", precomputed, [](const auto& metrics) { return metrics; });
    sparse_case<16>("sparse 16");
    sparse_case<32>("sparse 32");
    sparse_case<64>("sparse 64");
    dense_case<64>("dense 64");
    dense_case<1024>("dense 1024");
}
