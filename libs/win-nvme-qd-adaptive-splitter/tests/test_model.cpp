#include "check.hpp"
#include "nvme/model.hpp"

#include <cmath>

using namespace nvme;

static void near(double actual, double expected) {
    CHECK(std::abs(actual - expected) < 1e-11 * std::max(1.0, expected));
}

int main() {
    near(NvmeModel::bandwidth(0, 10), 0);
    near(NvmeModel::bandwidth(4096, 0), 0);
    near(NvmeModel::bandwidth(4096, 25), 0);
    near(NvmeModel::bandwidth(4096, 6), 0.455);
    near(NvmeModel::bandwidth(384 * kib, 8), (5.48 + 6.40) / 2);
    near(NvmeModel::bandwidth(512 * kib, 14), (6.73 + 6.55) / 2);
    near(NvmeModel::bandwidth(4096 * kib, 8), 7.12);
    ReadPlan plan;
    near(NvmeModel::measure(plan).gb_per_s, 0);
    near(NvmeModel::measure(plan).p99_us, 0);

    // Independent closed forms for mixed, split, and unsplit device traffic.
    std::array<ReadSpan, 8> batch{};
    for (std::size_t i = 0; i < batch.size(); ++i) {
        batch[i] = {i * 4 * 1024 * kib, (i % 2 ? 4u : 512u) * kib};
    }
    auto sample = [&](Settings settings) {
        CHECK(ReadPlanBuilder().build(batch, 32 * 1024 * kib, settings, plan) == PlanError::none);
        return NvmeModel::measure(plan);
    };
    const auto mixed = sample({8, 512 * kib});
    near(mixed.gb_per_s, 516.0 / (4.0 / 0.60 + 512.0 / 6.40));
    near(mixed.p99_us, 1.25 * 8 * 512 * kib / 6400);
    // Only one of eight commands is long. Its 4% slow mode is just
    // 0.5% of all completions, so p99 lies in its normal mode.
    for (auto& span : batch) span.length = 4 * kib;
    batch[0].length = 512 * kib;
    near(sample({8, 512 * kib}).p99_us, (95.0 / 96) * 8 * 512 * kib / 6400);
    for (auto& span : batch) span.length = 256 * kib;
    const auto split = sample({16, 128 * kib});
    near(split.gb_per_s, 6.2 * 288 / 320);
    near(split.p99_us, 1.25 * 16 * 128 * kib / (5.58 * 1000));
    for (auto& span : batch) span.length = 2048 * kib;
    const auto bulk = sample({8, 1024 * kib});
    near(bulk.gb_per_s, 7.12);
    near(bulk.p99_us, 1.25 * 8 * 1024 * kib / 7120);

    const ReadSpan one[]{{0, 4 * kib}};
    CHECK(ReadPlanBuilder().build(one, 4 * kib, {24, 1024 * kib}, plan) == PlanError::none);
    const auto random_sector = NvmeModel::measure(plan);
    near(random_sector.gb_per_s, 0.08);
    near(random_sector.p99_us, 64.0);
}
