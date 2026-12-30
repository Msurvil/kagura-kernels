#include "support.hpp"

#include <vector>

namespace pr = prefix_router;

namespace test {
void measure(pr::Policy policy, std::uint32_t length, std::uint32_t size) {
    pr::Config cfg{policy, size, length, length, 10000, 1, 1};
    pr::PrefixBatchRouter router(cfg);
    std::vector<pr::Token> tokens(length, 9);
    const auto& stats = router.statistics();
    for (pr::Token i = 0; i < size; ++i) {
        // Maximum fanout at the root. Every path competes for the entire cache.
        tokens[0] = i * 2654435761u;
        const auto before = stats.prefix_steps;
        CHECK(router.enqueue({i, tokens}, 0) == pr::Status::ok);
        CHECK(stats.prefix_steps - before == length);
    }
    for (pr::Token i = 0; i < size; ++i) {
        const auto before = stats.prefix_steps;
        CHECK(test::take(router).id == i);
        CHECK(stats.prefix_steps - before == (i == 0 ? 2u : 3u) * length);
        const auto dispatched = stats.prefix_steps;
        test::done(router, i);
        CHECK(stats.prefix_steps - dispatched == length);
    }
    CHECK(stats.evicted_tokens == (size - 1) * length);
    CHECK(router.waiting() == 0 && router.active() == 0);
}
} // namespace test

int main() {
    for (const auto policy : {pr::Policy::FCFS, pr::Policy::LPM, pr::Policy::PrefixAwareFair}) {
        for (const auto length : {1u, 8u, 64u}) {
            for (const auto size : {1u, 64u, 512u}) {
                test::measure(policy, length, size);
            }
        }
        test::measure(policy, 8192, 2);
    }
    return 0;
}
