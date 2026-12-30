#include "support.hpp"

namespace pr = prefix_router;

namespace test {
void ordering(pr::Policy policy, std::array<pr::RequestId, 4> expected) {
    pr::PrefixBatchRouter router(test::config(policy));
    test::add(router, 7, {4, 5, 6, 7});
    test::add(router, 5, {2, 3, 4, 5});
    test::add(router, 8, {4, 5, 9, 8});
    test::add(router, 1, {2, 3, 4, 2});
    std::array<pr::Dispatch, 4> batch{};
    CHECK(router.dispatch(0, batch).count == 4);
    for (std::size_t i = 0; i < batch.size(); ++i) {
        CHECK(batch[i].id == expected[i]);
    }
    CHECK(router.statistics().reused_tokens == 5);
}
} // namespace test

int main() {
    test::ordering(pr::Policy::FCFS, {7, 5, 8, 1});
    test::ordering(pr::Policy::LPM, {7, 8, 5, 1});
    test::ordering(pr::Policy::PrefixAwareFair, {5, 1, 7, 8});

    pr::PrefixBatchRouter lpm(test::config(pr::Policy::LPM));
    test::warm(lpm, {1, 2, 3});
    test::add(lpm, 40, {1, 9});
    test::add(lpm, 30, {1, 2, 3, 4});
    test::add(lpm, 10, {1, 2, 3, 8}, 0, 255);
    CHECK(test::take(lpm).id == 30);
    CHECK(test::take(lpm).id == 10);

    pr::PrefixBatchRouter fair(test::config());
    test::add(fair, 99, {8, 2, 3}, 0, 1);
    test::add(fair, 10, {8, 2, 1}, 0, 2);
    test::add(fair, 1, {8, 2, 4}, 0, 2);
    CHECK(test::take(fair).id == 10);
    test::add(fair, 3, {9, 8, 7, 6}, 1);
    test::add(fair, 4, {9, 8, 7, 6}, 1);
    CHECK(test::take(fair, 1).id == 1);
    CHECK(test::take(fair, 2).id == 99);
    CHECK(test::take(fair, 2).id == 3);
    CHECK(test::take(fair, 2).id == 4);

    pr::PrefixBatchRouter at_risk(test::config());
    test::warm(at_risk, {1, 2});
    test::warm(at_risk, {3, 4});
    test::add(at_risk, 1, {1, 2});
    test::add(at_risk, 2, {1, 2});
    test::add(at_risk, 3, {3, 4});
    CHECK(test::take(at_risk).id == 3);
    return 0;
}
