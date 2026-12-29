#include "check.hpp"
#include "leak_guard/guard.hpp"

#include <cmath>
#include <limits>

using namespace leak_guard;

int main() {
    // Endpoints are equal for RSS. FD count rises despite a negative trend.
    const std::array trace{ResourceSample{0, 10, 100, 8, 1},
                           ResourceSample{0, 10, 120, 10, 2},
                           ResourceSample{10, 10, 90, 12, 3},
                           ResourceSample{0, 10, 101, 14, 4}};
    GuardConfig limits{0, 3};
    auto run = [&] {
        MockSampler sampler(trace);
        return LeakRegressionGuard(limits).run(sampler, [] {});
    };
    const auto strict = run();
    CHECK(strict.exit_code() == 1);
    const auto& rss = strict.metric(Metric::rss);
    CHECK(rss.slope == 1 && rss.slope_exceeded() && !rss.delta_exceeded());
    const auto& fd = strict.metric(Metric::fd);
    CHECK(fd.slope < 0 && !fd.slope_exceeded() && fd.delta_exceeded());

    limits.max_rss_slope = 1;
    limits.max_fd_delta = 1;
    limits.max_vram_slope = 2;
    limits.max_vram_leak_bytes = 6;
    limits.max_close_wait_slope = 1;
    limits.max_close_wait_delta = 3;
    CHECK(run().exit_code() == 0);
    limits.max_vram_leak_bytes = 5;
    CHECK(run().metric(Metric::vram).delta_exceeded());
    CHECK(run().exit_code() == 1);
    limits.max_vram_leak_bytes = 6;
    limits.max_rss_slope = std::nextafter(1.0, 0.0);
    CHECK(run().exit_code() == 1);

    constexpr auto top = std::numeric_limits<std::uint64_t>::max();
    const std::array extremes{ResourceSample{top, 0}, ResourceSample{0, top}};
    MockSampler sampler(extremes);
    GuardConfig large{0, 1};
    large.max_virtual_slope = std::numeric_limits<double>::max();
    large.max_virtual_delta = top - 1;
    const auto report = LeakRegressionGuard(large).run(sampler, [] {});
    const auto& falling = report.metric(Metric::rss);
    CHECK(falling.decreased() && falling.delta_magnitude() == top);
    CHECK(!falling.delta_exceeded() && !falling.slope_exceeded());
    CHECK(report.metric(Metric::virtual_memory).delta_exceeded());
    CHECK(report.exit_code() == 1);
    large.max_virtual_delta = top;
    sampler.reset();
    CHECK(LeakRegressionGuard(large).run(sampler, [] {}).exit_code() == 0);
}
