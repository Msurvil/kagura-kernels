#include "check.hpp"

using namespace mxfp4;

int main() {
    const Candidate items[]{
        {1, 2, 0.25, 12, 5}, {0, 1, 0.75, 2, 5},
        {1, 0, 0.5, 8, 5}, {0, 3, 0.2, 5, 1}
    };
    UpgradeSelector s(items);
    CHECK(test::matches(s.select(Strategy::routing, 5), {{0, 1}}));
    CHECK(test::matches(s.select(Strategy::kld, 5), {{1, 2}}));
    CHECK(test::matches(s.select(Strategy::gradient, 5), {{0, 3}}));
    auto best = s.select(Strategy::exact, 5);
    CHECK(test::matches(best, {{1, 0}}));
    CHECK(best.kl_reduction == 4 && best.bytes == 5);
    CHECK(test::matches(s.select(Strategy::routing, 6), {{0, 1}, {0, 3}}));
    CHECK(test::matches(s.select(Strategy::gradient, 6), {{0, 3}, {1, 0}}));

    const Candidate ties[]{
        {8, 1, 0.25, 2, 10}, {1, 3, 0.25, 2, 10}, {1, 1, 0.25, 2, 10}, {3, 1, 0.25, 2, 10}
    };
    UpgradeSelector tied(ties);
    for (auto method : strategies) {
        CHECK(test::matches(tied.select(method, 29), {{1, 1}, {1, 3}}));
        CHECK(tied.select(method, 9).promoted.empty());
        CHECK(tied.select(method, 40).promoted.size() == 4);
    }

    const Candidate trap[]{
        {0, 0, 0.25, 48, 6}, {0, 1, 0.25, 36, 5}, {0, 2, 0.25, 36, 5}
    };
    UpgradeSelector example(trap);
    CHECK(example.select(Strategy::gradient, 10).kl_reduction == 12);
    const auto optimum = example.select(Strategy::exact, 10);
    CHECK(test::matches(optimum, {{0, 1}, {0, 2}}));
    CHECK(optimum.kl_reduction == 18);
}
