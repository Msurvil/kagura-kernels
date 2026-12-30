#include "prom_metrics/inference.hpp"

namespace prom_metrics {

bool Latency::observe(std::chrono::microseconds elapsed, RecentRing::Clock::time_point now) noexcept {
    if (elapsed.count() < 0) {
        return false;
    }
    const auto ticks = static_cast<std::uint64_t>(elapsed.count());
    if (!histogram.observe(ticks)) {
        return false;
    }
    recent.observe(ticks, now);
    return true;
}

InferenceMetrics::InferenceMetrics(Registry& registry, const Labels& labels,
                                   std::size_t capacity, std::chrono::milliseconds window)
    : ttft{RecentRing(capacity, window),
           registry.add_histogram("llm_ttft_seconds", "Time to first token in seconds.",
               {1000, 5000, 10000, 25000, 50000, 100000, 250000, 500000, 1000000, 2500000, 5000000},
               labels, Scale::micro)},
      tpot{RecentRing(capacity, window),
           registry.add_histogram("llm_tpot_seconds", "Time per output token in seconds.",
               {100, 250, 500, 1000, 2500, 5000, 10000, 25000, 50000, 100000, 250000},
               labels, Scale::micro)},
      requests(registry.add_counter("llm_requests_total", "Inference requests received.", labels)),
      active_requests(registry.add_gauge("llm_active_requests", "Requests in flight.", labels)),
      queue_depth(registry.add_gauge("llm_queue_depth", "Requests waiting for service.", labels)),
      kv_hit_ratio(registry.add_gauge("llm_kv_hit_ratio", "Fraction of KV cache lookups that hit.", labels)),
      vram_bytes(registry.add_gauge("llm_vram_bytes", "Device memory in use in bytes.", labels)) {}

} // namespace prom_metrics
