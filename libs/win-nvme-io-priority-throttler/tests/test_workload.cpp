#include "check.hpp"
#include "../bench/mixed_workload.hpp"

int main() {
    using namespace workload;
    const auto baseline = run(false);
    const auto controlled = run(true);
    CHECK(controlled == run(true));
    CHECK(controlled != run(true, 54321));
    CHECK(controlled.foreground_us.size() == baseline.foreground_us.size());
    CHECK(controlled.foreground_us.size() >= 8 * duration_us / burst_interval_us);
    CHECK(controlled.percentile(99) < baseline.percentile(99) / 2);
    CHECK(controlled.background_bytes > baseline.background_bytes / 2);
    CHECK(controlled.windows.size() >= 200);

    // Start saturated. After the initial cuts, require sustained oscillation
    // near the latency knee with both increases and cuts under continuing load.
    const nvme::ThrottlerConfig cfg;
    CHECK(controlled.windows.front().last_p99_us > cfg.p99_watermark_us);
    std::size_t cuts = 0;
    std::size_t increases = 0;
    auto previous = device_depth * prefetch_bytes;
    for (const auto& window : controlled.windows) {
        CHECK(window.bg_inflight_bytes <= window.bg_cap_bytes);
        CHECK(window.bg_cap_bytes <= device_depth * prefetch_bytes);
        CHECK(window.bg_qd <= cfg.max_bg_qd);
        const auto target = window.bg_target_bytes;
        if (window.last_p99_us > cfg.p99_watermark_us) {
            CHECK(target == std::max(cfg.min_bg_floor_bytes, previous / 2));
            ++cuts;
        } else {
            CHECK(target == std::min(previous + cfg.additive_increase_bytes,
                                     device_depth * prefetch_bytes));
            ++increases;
        }
        if (window.completed_windows > 10) {
            CHECK(target >= cfg.min_bg_floor_bytes && target <= 8 * prefetch_bytes);
            CHECK(window.last_p99_us <= cfg.p99_watermark_us * 3 / 2);
        }
        previous = target;
    }
    CHECK(cuts > 30 && increases > 30);
}
