#include "test.hpp"
#include <dualram/sweep.hpp>

#include <numeric>

using namespace dualram;

int main() {
    const Model large{{64, 256, 8}, 8 * MiB, 4 * MiB};
    const auto choices = Sweep(large, {16, 16}).splits();
    CHECK(choices.size() == 101);
    CHECK(choices.front() == HostSplit{0, 200});
    CHECK(choices[70] == HostSplit{70, 60});
    CHECK(choices[80] == HostSplit{80, 40});
    CHECK(choices.back() == HostSplit{100, 0});
    for (auto split : choices)
        CHECK((split.mid * large.mid_bytes + split.low * large.low_bytes) * 64 == 50 * GiB);
    const auto uneven = Sweep({{3, 8, 1}, 7, 3, 65}, {}).splits();
    CHECK(uneven == std::vector<HostSplit>{{0, 7}, {1, 4}, {2, 2}, {3, 0}});
    CHECK(Sweep({{1, 4, 1}, 7, 3, 0}, {}).splits() == std::vector<HostSplit>{{0, 0}});
    CHECK(Sweep({{1, 4, 1}, 7, 3}, {4}).splits() == std::vector<HostSplit>{{0, 0}});

    const Model model{{1, 5, 5}, 2'000'000, 1'000'000, 3'000'000};
    const Sweep sweep(model, {1, 1}, {100, 20, 10, 5});
    const auto splits = sweep.splits();
    CHECK(splits == std::vector<HostSplit>{{0, 3}, {1, 1}});
    const double weights[]{1, 1, 1, 1, 1};
    const auto analytical = sweep.analyze(splits, weights);
    CHECK(analytical[0].rates[index(Tier::ColdMiss)] == 0);
    CHECK(!analytical[1].observed);
    CHECK(close_to(analytical[1].mid_coverage, 0.4));
    CHECK(close_to(analytical[1].cold_bytes, 2'000'000));
    // One round: 8 MB VRAM, 3 MB RAM, 5 MB PCIe and 2 MB NVMe.
    CHECK(close_to(analytical[1].round_ms, 0.08 + 0.15 + 0.5 + 0.4));

    const Request requests[]{{0, 3}, {0, 2}, {0, 1}, {0, 0}, {0, 1}, {0, 2}, {0, 1}, {0, 4}};
    const auto simulated = sweep.simulate(splits, requests, 3);
    CHECK(simulated[1].observed->counters == Counters{{1, 1, 1, 1, 1}, 1});
    CHECK(simulated[1].observed->cold_bytes == 2'000'000);
    CHECK(simulated[0].observed->cold_bytes == 1'000'000);
    CHECK(simulated[1].host_bytes == model.host_budget_bytes);
    for (std::size_t i = 0; i < tier_count; ++i)
        CHECK(close_to(analytical[1].rates[i], simulated[1].rates[i]));
    CHECK(close_to(analytical[1].round_ms, simulated[1].round_ms));
    CHECK(close_to(analytical[1].mid_coverage, simulated[1].mid_coverage));

    const double skewed[]{5, 4, 3, 2, 1};
    const auto row = sweep.analyze(splits, skewed, 3)[1];
    CHECK(close_to(std::accumulate(row.rates.begin(), row.rates.end(), 0.), 1.));
    CHECK(close_to(row.mid_coverage, 8. / 15));
    CHECK(close_to(row.cold_bytes, 2'000'000));
    const double peak = std::numeric_limits<double>::max();
    const double extreme[]{peak, peak, 1, 1, 1};
    CHECK(close_to(sweep.analyze(splits, extreme)[1].rates[0], 0.5));
    const auto half = Sweep(model, {1, 1}, {200, 40, 20, 10}).simulate(splits, requests, 3);
    CHECK(close_to(half[1].round_ms, simulated[1].round_ms * 0.5));

    for (double invalid : {-1., 0., std::numeric_limits<double>::infinity(),
                            std::numeric_limits<double>::quiet_NaN()}) {
        expect_throw<std::invalid_argument>([&] { Sweep bad(model, {}, {1, 2, 3, invalid}); });
        const double bad_weights[]{invalid, 0, 0, 0, 0};
        expect_throw<std::invalid_argument>([&] { (void)sweep.analyze(splits, bad_weights); });
    }
    const HostSplit oversize[]{{1, 2}};
    const Request bad[]{{1, 1}, {0, 2}};
    expect_throw<std::invalid_argument>([&] { (void)sweep.analyze(oversize, weights); });
    expect_throw<std::invalid_argument>([&] { (void)sweep.simulate(oversize, requests); });
    expect_throw<std::invalid_argument>([&] { (void)sweep.analyze(splits, {}); });
    expect_throw<std::invalid_argument>([&] { (void)sweep.analyze(splits, weights, 0); });
    expect_throw<std::invalid_argument>([&] { (void)sweep.simulate(splits, requests, 8); });
    expect_throw<std::invalid_argument>([&] { (void)sweep.simulate(splits, bad, 1); });
    expect_throw<std::invalid_argument>([&] { (void)sweep.simulate(splits, bad); });
}
