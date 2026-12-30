#include "support.hpp"

#include <algorithm>
#include <random>
#include <vector>

namespace pr = prefix_router;

namespace test {
// Check the stronger invariant after each variable-sized batch. Even if
// subsequent service slows to the guaranteed minimum, FIFO still fits.
void variable_service() {
    std::mt19937 random(842);
    for (pr::Token width = 1; width <= 5; ++width) {
        const pr::Milliseconds bound = 3 * ((19 + width - 1) / width) + 2;
        pr::PrefixBatchRouter router({pr::Policy::PrefixAwareFair, 19, 2, 8, bound, 3, width});
        std::vector<pr::Milliseconds> arrivals;
        std::vector<std::size_t> live;
        std::array<pr::Dispatch, 8> batch{};
        pr::Milliseconds now = 0;
        for (unsigned round = 0; round < 500 || !live.empty(); ++round) {
            if (round < 500) {
                const auto count = std::min<std::size_t>(19 - live.size(), random() % 13);
                for (std::size_t i = 0; i < count; ++i) {
                    const auto id = arrivals.size();
                    const auto key = id % 7 ? 1u : static_cast<pr::Token>(id + 2);
                    test::add(router, id, {key, 2}, now, static_cast<std::uint8_t>(id % 3));
                    arrivals.push_back(now);
                    live.push_back(id);
                }
            }
            now += 1 + random() % 3;
            const auto slots = width + random() % 4;
            const auto result = router.dispatch(now, std::span{batch}.first(slots));
            CHECK(result.status == pr::Status::ok && result.count == std::min<std::size_t>(live.size(), slots));
            for (std::size_t i = 0; i < result.count; ++i) {
                const auto it = std::find(live.begin(), live.end(), batch[i].id);
                CHECK(it != live.end() && now - arrivals[*it] <= bound);
                live.erase(it);
                test::done(router, batch[i].id);
            }
            for (std::size_t i = 0; i < live.size(); ++i) {
                CHECK(now - arrivals[live[i]] + (1 + i / width) * 3 <= bound);
            }
        }
        CHECK(router.statistics().completed == arrivals.size());
        CHECK(router.statistics().late_dispatches == 0);
    }
}
} // namespace test

int main() {
    test::variable_service();
    // The isolated request competes with an unending stream of perfect hits.
    pr::Config cfg{pr::Policy::PrefixAwareFair, 4, 4, 16, 16, 2, 1};
    pr::PrefixBatchRouter fair(cfg);
    test::warm(fair, {7, 7});
    test::add(fair, 0, {1}, 1);
    bool served = false;
    for (pr::Milliseconds now = 2; now <= 40; now += 2) {
        test::add(fair, now, {7, 7}, now, 255);
        const auto out = test::take(fair, now);
        if (out.id == 0) {
            CHECK(now == 16 && out.oldest_first && out.score.wait_age_ms == 15);
            served = true;
        }
        test::done(fair, out.id);
    }
    CHECK(served && fair.statistics().late_dispatches == 0);

    // A full queue, non-divisible batch size and ongoing arrivals exercise
    // the tight bound. Every request can use its entire service budget.
    cfg = {pr::Policy::PrefixAwareFair, 7, 3, 4, 12, 3, 2};
    pr::PrefixBatchRouter tight(cfg);
    std::array<pr::Dispatch, 2> out{};
    std::array<bool, 407> seen{};
    for (pr::Token i = 0; i < 7; ++i) test::add(tight, i, {i});
    pr::Token admitted = 7;
    pr::Token completed = 0;
    for (pr::Milliseconds now = 3; tight.waiting(); now += 3) {
        const auto batch = tight.dispatch(now, out);
        CHECK(batch.status == pr::Status::ok && batch.count > 0);
        for (std::size_t i = 0; i < batch.count; ++i) {
            const auto& item = out[i];
            CHECK(item.id == completed++ && !seen[item.id]);
            CHECK(item.oldest_first && item.score.wait_age_ms <= cfg.max_wait_ms);
            seen[item.id] = true;
            test::done(tight, item.id);
            if (admitted < seen.size()) {
                test::add(tight, admitted, {1, 1}, now, 255);
                ++admitted;
            }
        }
    }
    CHECK(completed == seen.size() && tight.statistics().max_observed_wait_ms == 12);
    CHECK(tight.active() == 0 && tight.statistics().late_dispatches == 0);

    // The clock can jump beyond the service contract. Late work stays visible.
    test::add(tight, 9, {1}, 1000);
    CHECK(test::take(tight, 1013).oldest_first);
    CHECK(tight.statistics().late_dispatches == 1);
    return 0;
}
