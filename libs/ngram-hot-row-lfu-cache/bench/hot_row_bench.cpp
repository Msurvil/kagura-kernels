#include <ngram/hot_row_cache.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using namespace ngram;
using Clock = std::chrono::steady_clock;

constexpr std::size_t universe = 131072;
constexpr std::size_t width = 4096;
constexpr std::size_t batch = 256;
constexpr std::size_t warmup = 262144;
constexpr std::size_t training = 524288;
constexpr std::size_t timed = 1048576;
constexpr std::size_t workers = 4;
constexpr std::size_t repetitions = 3;
constexpr std::uint64_t seed = 20261229;
using Trace = std::span<const RowId>;

std::vector<RowId> make_trace(double alpha) {
    std::vector<double> cdf(universe);
    double total = 0;
    for (std::size_t i = 0; i < universe; ++i) {
        total += std::pow(static_cast<double>(i + 1), -alpha);
        cdf[i] = total;
    }
    std::mt19937_64 rng(seed);
    std::vector<RowId> trace(warmup + training + timed);
    for (auto& id : trace) {
        const double x = static_cast<double>(rng() >> 11) * 0x1p-53 * total;
        id = static_cast<RowId>(std::lower_bound(cdf.begin(), cdf.end(), x) - cdf.begin());
    }
    return trace;
}

// Count reads for a storage client that already coalesces identical requests.
std::size_t baseline_reads(Trace ids) {
    std::vector<std::size_t> seen(universe, 0);
    std::size_t count = 0;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (seen[ids[i]] != i / batch + 1) ++count;
        seen[ids[i]] = i / batch + 1;
    }
    return count;
}

double train(HotRowCache& cache, Trace trace) {
    std::array<RowView, batch> views;
    std::array<std::size_t, batch> misses{};
    std::array<RowInput, batch> inputs{};
    // Simulate a fetch with a prepared buffer for each possible batch position.
    std::vector<std::array<std::byte, width>> storage(batch);
    std::size_t hits = 0;
    for (std::size_t i = 0; i < trace.size(); i += batch) {
        const auto ids = trace.subspan(i, batch);
        const auto n = cache.lookup_batch(ids, views, misses);
        for (auto& view : views) {
            if (i >= warmup && view) ++hits;
            view.reset();
        }
        for (std::size_t j = 0; j < n; ++j) {
            const auto id = ids[misses[j]];
            storage[j][0] = static_cast<std::byte>(id & 255);
            inputs[j] = {id, storage[j]};
        }
        if (cache.insert_batch(std::span(inputs).first(n)) != n)
            throw std::runtime_error("unexpected busy fill");
    }
    return 100.0 * static_cast<double>(hits) / training;
}

struct Measurement {
    double rate;
    double p50;
    double p99;
    double saved;
    std::size_t hits;
};

struct alignas(64) Sample {
    std::vector<double> latency;
    std::size_t misses = 0;
    std::size_t hits = 0;
    Clock::time_point end;
};

Measurement measure(HotRowCache& cache, Trace trace, std::size_t baseline, std::size_t threads) {
    std::array<Sample, workers> samples;
    std::atomic_size_t ready{0};
    std::atomic<bool> start{false};
    std::vector<std::thread> pool;
    const auto batches = trace.size() / batch;
    for (std::size_t t = 0; t < threads; ++t) {
        auto& sample = samples[t];
        sample.latency.reserve(batches / threads);
        pool.emplace_back([&, t] {
            auto& out = samples[t];
            std::array<RowView, batch> views;
            std::array<std::size_t, batch> misses{};
            ++ready;
            while (!start.load()) std::this_thread::yield();
            for (std::size_t i = t; i < batches; i += threads) {
                const auto ids = trace.subspan(i * batch, batch);
                const auto begin = Clock::now();
                out.misses += cache.lookup_batch(ids, views, misses);
                for (std::size_t j = 0; j < batch; ++j) {
                    if (views[j]) {
                        if (views[j].data()[0] != static_cast<std::byte>(ids[j] & 255))
                            std::abort();
                        ++out.hits;
                        views[j].reset();
                    }
                }
                out.latency.push_back(std::chrono::duration<double, std::micro>(
                    Clock::now() - begin).count());
            }
            out.end = Clock::now();
        });
    }
    while (ready.load() != threads) std::this_thread::yield();
    const auto begin = Clock::now();
    start.store(true);
    for (auto& thread : pool) thread.join();
    auto end = begin;
    std::size_t hits = 0;
    std::size_t misses = 0;
    std::vector<double> latency;
    for (const auto& sample : samples) {
        end = std::max(end, sample.end);
        hits += sample.hits;
        misses += sample.misses;
        latency.insert(latency.end(), sample.latency.begin(), sample.latency.end());
    }
    std::sort(latency.begin(), latency.end());
    const auto seconds = std::chrono::duration<double>(end - begin).count();
    const auto saved = static_cast<double>(baseline - misses) * width;
    return {static_cast<double>(trace.size()) / seconds / 1e6,
            latency[batches / 2], latency[batches * 99 / 100], saved / seconds / 1e9, hits};
}

Measurement median(HotRowCache& cache, Trace trace, std::size_t baseline, std::size_t threads) {
    std::array<Measurement, repetitions> values;
    for (auto& m : values) m = measure(cache, trace, baseline, threads);
    std::sort(values.begin(), values.end(),
              [](const auto& a, const auto& b) { return a.rate < b.rate; });
    return values[repetitions / 2];
}
} // namespace

int main() {
    std::printf("Zipf seed=%llu ids=%zu row=%zu batch=%zu warmup=%zu online=%zu timed=%zu "
                "threads=1/%zu median_of=%zu\n", static_cast<unsigned long long>(seed),
                universe, width, batch, warmup, training, timed, workers, repetitions);
    std::puts("policy alpha capacity online_hit% timed_hit% 1T_Mrows/s 4T_Mrows/s "
              "1T_p50_us 1T_p99_us 4T_p50_us 4T_p99_us 4T_saved_GB/s");
    for (int a = 8; a <= 13; ++a) {
        const auto alpha = a / 10.0;
        const auto trace = make_trace(alpha);
        const auto requests = Trace(trace).last(timed);
        const auto baseline = baseline_reads(requests);
        for (auto policy : {Policy::lfu, Policy::w_tinylfu}) {
            HotRowCache cache({32u << 20, width, 32, policy});
            const auto online = train(cache, Trace(trace).first(warmup + training));
            const auto one = median(cache, requests, baseline, 1);
            const auto many = median(cache, requests, baseline, workers);
            if (one.hits != many.hits) return 1;
            std::printf("%-6s %.1f %zu %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f\n",
                        policy == Policy::lfu ? "LFU" : "WTiny", alpha, cache.capacity(),
                        online, 100.0 * static_cast<double>(one.hits) / timed, one.rate,
                        many.rate, one.p50, one.p99, many.p50, many.p99, many.saved);
            std::fflush(stdout);
        }
    }
}
