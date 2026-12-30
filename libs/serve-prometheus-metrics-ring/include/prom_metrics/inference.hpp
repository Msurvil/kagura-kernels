#pragma once

#include "prom_metrics/recent.hpp"
#include "prom_metrics/registry.hpp"

namespace prom_metrics {

struct Latency {
    RecentRing recent;
    AtomicHistogram& histogram;

    // Success refers to the lifetime histogram. Recent coverage is reported
    // separately in RecentSummary::complete.
    bool observe(std::chrono::microseconds elapsed,
                 RecentRing::Clock::time_point now = RecentRing::Clock::now()) noexcept;
};

struct InferenceMetrics {
    explicit InferenceMetrics(Registry& registry, const Labels& labels = {},
                              std::size_t capacity = 8192,
                              std::chrono::milliseconds window = std::chrono::seconds(10));

    Latency ttft;
    Latency tpot;
    AtomicCounter& requests;
    AtomicGauge& active_requests;
    AtomicGauge& queue_depth;
    AtomicGauge& kv_hit_ratio;
    AtomicGauge& vram_bytes;
};

} // namespace prom_metrics
