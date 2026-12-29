#include "check.hpp"
#include "leak_guard/guard.hpp"

#include <array>

using namespace leak_guard;

namespace {

struct Model final : Sampler {
    ResourceSample usage{0, 0, 3, 0, 0};
    std::uint32_t cycles{};
    std::uint32_t reads{};

    void infer() {
        ++cycles;
        if (cycles <= 3) {
            usage.rss_bytes += 1024;
            usage.virtual_bytes += 4096;
            *usage.vram_bytes += 512;
        }
    }
    std::optional<ResourceSample> sample() override {
        CHECK(cycles == 3 + reads);
        ++reads;
        return usage;
    }
};

} // namespace

int main() {
    Model model;
    const LeakRegressionGuard guard({.warmup_iterations = 3, .measured_iterations = 8,
                                     .require_vram = true, .require_close_wait = true});
    const auto stable = guard.run(model, [&] { model.infer(); });
    CHECK(stable.status == Status::passed && stable.exit_code() == 0);
    CHECK(model.cycles == 11 && model.reads == 9);
    CHECK(stable.completed_warmups == 3 && stable.completed_iterations == 8);
    CHECK(stable.samples == 9);
    CHECK(stable.metric(Metric::rss).start == 3072);
    CHECK(stable.metric(Metric::virtual_memory).end == 12288);
    CHECK(stable.metric(Metric::vram).end == 1536);
    for (const auto& metric : stable.metrics) {
        CHECK(metric.available && metric.slope == 0 && metric.delta_magnitude() == 0);
    }

    const std::array trace{ResourceSample{100, 200, 4}, ResourceSample{90, 200, 4},
                           ResourceSample{100, 200, 4}};
    MockSampler sampler(trace);
    const LeakRegressionGuard repeated({.warmup_iterations = 0, .measured_iterations = 2});
    for (int trial = 0; trial < 2; ++trial) {
        sampler.reset();
        int runs = 0;
        const auto result = repeated.run(sampler, [&] { ++runs; return true; });
        CHECK(result.status == Status::passed && result.samples == 3);
        CHECK(result.metric(Metric::rss).slope == 0);
        CHECK(!result.metric(Metric::vram).available);
        CHECK(!result.metric(Metric::close_wait).available);
        CHECK(runs == 2 && sampler.consumed() == 3);
    }

    // A single cycle still has two endpoints and a defined fit.
    const std::array jump{ResourceSample{1}, ResourceSample{2}};
    MockSampler one(jump);
    const auto report = LeakRegressionGuard({.warmup_iterations = 0, .measured_iterations = 1})
                            .run(one, [] {});
    CHECK(report.status == Status::leaked && report.exit_code() == 1);
    CHECK(report.metric(Metric::rss).slope == 1);
    CHECK(report.metric(Metric::rss).delta_magnitude() == 1);
}
