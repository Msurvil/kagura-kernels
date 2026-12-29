#include "tier_replay/workload.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace tier_replay {
namespace {

class DeterministicRng {
public:
    explicit DeterministicRng(std::uint64_t seed) : state_(seed == 0 ? 0x9e3779b97f4a7c15ULL : seed) {}
    std::uint64_t next() {
        std::uint64_t x = state_;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        state_ = x;
        return x * 0x2545F4914F6CDD1DULL;
    }
    std::size_t uniform(std::size_t bound) { return bound == 0 ? 0 : static_cast<std::size_t>(next() % bound); }
    double unit() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
private:
    std::uint64_t state_;
};

std::uint64_t item_size(std::size_t key) {
    switch (key % 5) {
    case 0: return 2'500'000;
    case 1: return 4'000'000;
    case 2: return 8'000'000;
    case 3: return 1'500'000;
    default: return 6'000'000;
    }
}

std::size_t weighted_zipf(const std::vector<double>& cdf, DeterministicRng& rng) {
    if (cdf.empty()) return 0;
    const double u = rng.unit();
    const auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
    return static_cast<std::size_t>(it == cdf.end() ? cdf.size() - 1 : it - cdf.begin());
}

} // namespace

Trace zipfian_stationary(std::size_t events, std::size_t items, double exponent, std::uint64_t seed) {
    Trace trace;
    trace.reserve(events);
    DeterministicRng rng(seed);
    std::vector<double> cdf;
    cdf.reserve(items);
    double normalizer = 0.0;
    for (std::size_t rank = 1; rank <= items; ++rank) normalizer += 1.0 / std::pow(static_cast<double>(rank), std::max(0.01, exponent));
    double cumulative = 0.0;
    for (std::size_t rank = 1; rank <= items; ++rank) {
        cumulative += (1.0 / std::pow(static_cast<double>(rank), std::max(0.01, exponent))) / normalizer;
        cdf.push_back(cumulative);
    }
    if (!cdf.empty()) cdf.back() = 1.0;
    for (std::size_t i = 0; i < events; ++i) {
        const auto key = weighted_zipf(cdf, rng);
        trace.push_back({static_cast<std::uint32_t>(key), item_size(key), 1.0});
    }
    return trace;
}

Trace phase_shift_drifting(std::size_t events, std::size_t items, std::size_t phase_length, std::uint64_t seed) {
    Trace trace;
    trace.reserve(events);
    DeterministicRng rng(seed);
    if (items == 0) return trace;
    phase_length = std::max<std::size_t>(1, phase_length);
    for (std::size_t i = 0; i < events; ++i) {
        const std::size_t phase = i / phase_length;
        const std::size_t hot_base = (phase * std::max<std::size_t>(1, items / 4)) % items;
        const std::size_t hot_span = std::max<std::size_t>(1, items / 8);
        const bool hot = (rng.next() % 100) < 82;
        const auto key = hot ? (hot_base + rng.uniform(hot_span)) % items : rng.uniform(items);
        trace.push_back({static_cast<std::uint32_t>(key), item_size(key), hot ? 2.0 : 0.5});
    }
    return trace;
}

Trace mixed_size_hot_cold(std::size_t events, std::size_t items, std::uint64_t seed) {
    Trace trace;
    trace.reserve(events);
    DeterministicRng rng(seed);
    if (items == 0) return trace;
    const std::size_t hot_count = std::max<std::size_t>(1, items / 8);
    for (std::size_t i = 0; i < events; ++i) {
        const bool hot = (rng.next() % 100) < 88;
        const auto key = hot ? rng.uniform(hot_count) : hot_count + rng.uniform(items - hot_count);
        const auto bytes = hot ? (key % 2 == 0 ? 8'000'000ULL : 6'000'000ULL)
                               : (key % 3 == 0 ? 1'500'000ULL : 2'500'000ULL);
        trace.push_back({static_cast<std::uint32_t>(key), bytes, hot ? 3.0 : 0.25});
    }
    return trace;
}

Trace bursty_scan_pollution(std::size_t events, std::size_t items, std::size_t burst_length, std::uint64_t seed) {
    Trace trace;
    trace.reserve(events);
    DeterministicRng rng(seed);
    if (items == 0) return trace;
    burst_length = std::max<std::size_t>(4, burst_length);
    const std::size_t hot_count = std::max<std::size_t>(1, items / 16);
    for (std::size_t i = 0; i < events; ++i) {
        const std::size_t phase = i / burst_length;
        const bool scan = (phase % 3) == 1;
        std::size_t key;
        if (scan) key = (phase * burst_length + (i % burst_length)) % items;
        else key = rng.uniform(hot_count);
        trace.push_back({static_cast<std::uint32_t>(key), item_size(key), scan ? 0.1 : 4.0});
    }
    return trace;
}

std::vector<Workload> deterministic_workloads(std::size_t events, std::size_t items, std::uint64_t seed) {
    return {
        {"zipfian-stationary", zipfian_stationary(events, items, 1.1, seed)},
        {"phase-shift-drifting", phase_shift_drifting(events, items, std::max<std::size_t>(32, events / 8), seed + 1)},
        {"mixed-size-hot-cold", mixed_size_hot_cold(events, items, seed + 2)},
        {"bursty-scan-pollution", bursty_scan_pollution(events, items, 64, seed + 3)}
    };
}

} // namespace tier_replay
