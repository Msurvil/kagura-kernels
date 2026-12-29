#include "check.hpp"
#include "leak_guard/guard.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

using namespace leak_guard;

namespace {

struct Linear final : Sampler {
    std::uint64_t index{};

    std::optional<ResourceSample> sample() override {
        const auto i = index++;
        return ResourceSample{i, 3 * i, 5 * i, 100 * i, 65536 * i};
    }
};

// Independent two-pass least squares on the original, unweighted trace.
double reference(std::span<const ResourceSample> trace) {
    long double mean_x = 0;
    long double mean_y = 0;
    for (std::size_t i = 0; i < trace.size(); ++i) {
        mean_x += static_cast<long double>(i);
        mean_y += static_cast<long double>(trace[i].rss_bytes);
    }
    mean_x /= static_cast<long double>(trace.size());
    mean_y /= static_cast<long double>(trace.size());
    long double covariance = 0;
    long double variance = 0;
    for (std::size_t i = 0; i < trace.size(); ++i) {
        const auto dx = static_cast<long double>(i) - mean_x;
        covariance += dx * (static_cast<long double>(trace[i].rss_bytes) - mean_y);
        variance += dx * dx;
    }
    return static_cast<double>(covariance / variance);
}

} // namespace

int main() {
    std::array<ResourceSample, 258> storage{};
    std::uint32_t seed = 20260131;
    for (std::uint32_t cycles = 1; cycles < storage.size(); ++cycles) {
        const auto trace = std::span{storage}.first(cycles + 1);
        for (auto& point : trace) {
            seed = seed * 1664525u + 1013904223u;
            point.rss_bytes = seed % 100000;
            point.virtual_bytes = std::numeric_limits<std::uint64_t>::max() - point.rss_bytes;
        }
        const double expected = reference(trace);
        MockSampler sampler(trace);
        const auto result = LeakRegressionGuard({0, cycles}).run(sampler, [] {});
        const double actual = result.metric(Metric::rss).slope;
        CHECK(std::abs(actual - expected) <= 1e-10 * std::max(1.0, std::abs(expected)));
        CHECK(result.metric(Metric::virtual_memory).slope == -actual);
    }

    // Ensure the high words and the carry from the low words cancel correctly.
    constexpr auto top = std::numeric_limits<std::uint64_t>::max();
    for (std::size_t i = 0; i < storage.size(); ++i) {
        storage[i] = {top - 257 + i, top - i, top, i, top - 514 + 2 * i};
    }
    MockSampler near_limit(storage);
    const auto result = LeakRegressionGuard({0, 257}).run(near_limit, [] {});
    CHECK(result.metric(Metric::rss).slope == 1);
    CHECK(result.metric(Metric::virtual_memory).slope == -1);
    CHECK(result.metric(Metric::fd).slope == 0);
    CHECK(result.metric(Metric::vram).slope == 1);
    CHECK(result.metric(Metric::close_wait).slope == 2);

    constexpr auto boundary = std::uint64_t{1} << 53;
    const std::array ties{ResourceSample{}, ResourceSample{boundary + 1, boundary + 3}};
    MockSampler midway(ties);
    const auto rounded = LeakRegressionGuard({0, 1}).run(midway, [] {});
    CHECK(rounded.metric(Metric::rss).slope == static_cast<double>(boundary));
    CHECK(rounded.metric(Metric::virtual_memory).slope == static_cast<double>(boundary + 4));

    // Products can cross the 53-bit precision boundary even for low slopes.
    // An exactly equal limit must still pass.
    for (auto cycles : {129301u, 221101u, 262145u, 262149u}) {
        Linear linear;
        GuardConfig limits{0, cycles};
        limits.max_rss_slope = 1;
        limits.max_virtual_slope = 3;
        limits.max_fd_slope = 5;
        limits.max_vram_slope = 100;
        limits.max_close_wait_slope = 65536;
        limits.max_rss_delta = limits.max_virtual_delta = limits.max_fd_delta = top;
        limits.max_vram_leak_bytes = limits.max_close_wait_delta = top;
        const auto large = LeakRegressionGuard(limits).run(linear, [] {});
        CHECK(large.exit_code() == 0);
        for (const auto& metric : large.metrics) {
            CHECK(metric.slope == metric.max_slope);
        }
    }
}
