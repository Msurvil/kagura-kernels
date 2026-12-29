#include "check.hpp"
#include "nvme/model.hpp"

using namespace nvme;

namespace {
Measurement evaluate(std::span<const ReadSpan> requests, Settings settings) {
    ReadPlan plan;
    CHECK(settings.valid());
    CHECK(ReadPlanBuilder(sector_bytes).build(requests, 128 * 1024 * kib, settings, plan) == PlanError::none);
    return NvmeModel::measure(plan);
}

double compete(AdaptiveQdController& controller, std::span<const ReadSpan> requests) {
    double oracle = 0;
    for (unsigned depth = 8; depth <= 24; ++depth) {
        for (const auto bytes : split_sizes) {
            oracle = std::max(oracle, evaluate(requests, {depth, bytes}).gb_per_s);
        }
    }
    CHECK(oracle > 0);
    unsigned steps = 0;
    while (!controller.settled() && steps < 15) {
        const auto observation = evaluate(requests, controller.next());
        CHECK(controller.observe(observation));
        CHECK(controller.best().valid());
        ++steps;
    }
    CHECK(controller.settled() && controller.best() == controller.next());
    const auto chosen = controller.best();
    const auto result = evaluate(requests, chosen);
    const auto ratio = result.gb_per_s / oracle;
    if (ratio < 0.95) {
        std::fprintf(stderr, "batch=%zu bytes=%llu QD=%u split=%u got=%.5f oracle=%.5f\n",
                     requests.size(), static_cast<unsigned long long>(requests[0].length),
                     chosen.target_qd, chosen.split_bytes, result.gb_per_s, oracle);
    }
    CHECK(ratio >= 0.95 && ratio <= 1);
    for (int i = 0; i < 32; ++i) {
        CHECK(controller.observe(result) && controller.next() == chosen && controller.settled());
    }
    return ratio;
}
} // namespace

int main() {
    constexpr std::array<std::uint32_t, 4> regimes{4, 256, 512, 2048};
    std::array<ReadSpan, max_requests> requests{};
    double worst = 1;
    for (std::size_t regime = 0; regime <= regimes.size(); ++regime) {
        for (std::size_t i = 0; i < requests.size(); ++i) {
            const auto index = regime == regimes.size() ? i % regimes.size() : regime;
            requests[i] = {(i * 13 % 32) * 4ULL * 1024 * kib, regimes[index] * kib};
            AdaptiveQdController controller;
            const auto batch = std::span(requests).first(i + 1);
            worst = std::min(worst, compete(controller, batch));
            for (int j = 0; j < 270; ++j) {
                CHECK(controller.observe(evaluate(batch, controller.next())));
                CHECK(controller.settled());
            }
        }
    }
    std::printf("Worst throughput over 160 batches = %.4f%% of oracle\n", worst * 100);

    AdaptiveQdController live;
    for (const auto size_kib : regimes) {
        for (auto& request : requests) request.length = size_kib * kib;
        if (live.settled()) {
            // Some transitions look identical at the old operating point.
            // Allow a maintenance probe to detect them before the new search.
            unsigned detection = 0;
            while (live.settled() && detection < 66) {
                CHECK(live.observe(evaluate(requests, live.next())));
                ++detection;
            }
            CHECK(!live.settled() && detection >= 2);
        }
        compete(live, requests);
    }
}
