#include "check.hpp"
#include "leak_guard/guard.hpp"

#include <limits>

using namespace leak_guard;

namespace {
struct ThrowingSampler final : Sampler {
    std::optional<ResourceSample> sample() override { throw 42; }
};
} // namespace

int main() {
    constexpr auto infinity = std::numeric_limits<double>::infinity();
    constexpr auto nan_value = std::numeric_limits<double>::quiet_NaN();
    const std::array trace{ResourceSample{}, ResourceSample{3}};
    MockSampler sampler(trace);
    int called = 0;
    for (const auto& invalid : {GuardConfig{0, 0}, GuardConfig{.max_rss_slope = -1},
                                GuardConfig{.max_fd_slope = infinity},
                                GuardConfig{.max_vram_slope = nan_value}}) {
        const auto report = LeakRegressionGuard(invalid).run(sampler, [&] { ++called; });
        CHECK(report.status == Status::invalid_config && report.exit_code() == 2);
    }
    CHECK(called == 0 && sampler.consumed() == 0);
    const auto warm = LeakRegressionGuard{}.run(sampler, [&] { return ++called < 2; });
    CHECK(warm.status == Status::lifecycle_failed && warm.completed_warmups == 1);
    CHECK(warm.exit_code() == 2 && sampler.consumed() == 0);

    const LeakRegressionGuard guard({0, 2});
    const auto thrown = guard.run(sampler, [] { throw 17; });
    CHECK(thrown.status == Status::lifecycle_failed && thrown.samples == 1);
    CHECK(thrown.completed_iterations == 0);
    ThrowingSampler throwing;
    CHECK(guard.run(throwing, [] {}).status == Status::sampling_failed);

    sampler.reset();
    const auto exhausted = guard.run(sampler, [] {});
    CHECK(exhausted.status == Status::sampling_failed && exhausted.exit_code() == 2);
    CHECK(exhausted.completed_iterations == 2 && exhausted.samples == 2);
    CHECK(!exhausted.metric(Metric::rss).available);

    for (bool need_vram : {true, false}) {
        sampler.reset();
        const auto required = LeakRegressionGuard({0, 1, need_vram, !need_vram})
                                  .run(sampler, [] {});
        CHECK(required.status == Status::missing_metric && required.exit_code() == 2);
        CHECK(required.samples == 0 && required.completed_iterations == 0);
    }
    const ResourceSample present{0, 0, 0, 0, 0};
    for (const auto& changing : {std::array{present, ResourceSample{}},
                                 std::array{ResourceSample{}, present}}) {
        MockSampler inconsistent(changing);
        const auto result = guard.run(inconsistent, [] {});
        CHECK(result.status == Status::inconsistent_metrics && result.samples == 1);
        CHECK(result.exit_code() == 2);
    }
}
