// SPDX-License-Identifier: MIT
#include <tier_cache/cache.hpp>

#include "../workloads/trace.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <stdexcept>

namespace {

using Trace = std::vector<workload::Request>;
struct Measurement {
    double ns;
    workload::Metrics metrics;
};

template<class Cache>
Measurement measure(const Trace& trace) {
    using Clock = std::chrono::steady_clock;
    std::array<double, 7> samples{};
    workload::Metrics metrics;
    for (double& sample : samples) {
        Cache cache(workload::capacity, workload::slots);
        workload::warm(cache);
        const auto begin = Clock::now();
        metrics = workload::replay(cache, trace);
        const auto end = Clock::now();
        sample = std::chrono::duration<double, std::nano>(end - begin).count() /
                 static_cast<double>(trace.size());
        if (!cache.check_invariants()) throw std::runtime_error("invariant failed");
    }
    std::sort(samples.begin(), samples.end());
    return {samples[samples.size() / 2], metrics};
}

void report(const char* name, const Measurement& run, std::size_t n) {
    const auto& m = run.metrics;
    std::printf("  %-17s %7.2f ns/op   hit %6.2f%%   decode hit %6.2f%%   miss bytes %" PRIu64 "\n",
                name, run.ns, 100.0 * static_cast<double>(m.hits) / static_cast<double>(n),
                100.0 * static_cast<double>(m.decode_hits) / static_cast<double>(m.decode_requests),
                m.missed_bytes);
}

void compare(const char* name, const Trace& trace) {
    std::printf("%s (%zu operations)\n", name, trace.size());
    const auto lru = measure<tier_cache::LruCache>(trace);
    const auto hybrid = measure<tier_cache::HybridCache>(trace);
    report("LRU", lru, trace.size());
    report("ARC + W-TinyLFU", hybrid, trace.size());
    const auto saved = static_cast<std::int64_t>(lru.metrics.missed_bytes) -
                       static_cast<std::int64_t>(hybrid.metrics.missed_bytes);
    std::printf("  bytes saved vs LRU: %" PRId64 " (%.1f MiB)\n", saved,
                static_cast<double>(saved) / workload::mib);
}

Trace rotating_decode() {
    auto requests = workload::trace(2048, false);
    for (std::size_t i = 0; i < requests.size(); ++i) {
        const auto phase = static_cast<unsigned>(i / workload::decode_length);
        requests[i].key.layer += 16 * ((phase + 1) % 4);
    }
    return requests;
}

} // namespace

int main() {
    std::puts("Median of 7 timed replays, 128 warm experts, 9.6/7.1 MiB, Zipf s=1.05");
    compare("Decode", workload::trace(2048, false));
    compare("Alternating 1024 prefill / 256 decode", workload::trace(512, true));
    compare("Rotating decode set every 256 requests", rotating_decode());
}
