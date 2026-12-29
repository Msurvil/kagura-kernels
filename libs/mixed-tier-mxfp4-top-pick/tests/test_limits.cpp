#include "check.hpp"

using namespace mxfp4;

int main() {
    const Candidate items[]{
        {2, 0, 0.50, 30, 9}, {2, 1, 0.30, 20, 5}, {2, 2, 0.10, 10, 3},
        {5, 0, 0.40, 30, 7}, {5, 1, 0.25, 10, 4}, {99, 2, 1.0, 200, 1}
    };
    const LayerLimit limits[]{{99, 0, 0}, {5, 1, 1}, {2, 1}};
    UpgradeSelector s(items, limits);
    for (auto method : strategies) {
        CHECK(test::throws([&] { (void)s.select(method, 6); }));
        CHECK(test::matches(s.select(method, 7), {{2, 2}, {5, 1}}));
        CHECK(test::matches(s.select(method, 10), {{2, 2}, {5, 0}}));
        CHECK(test::matches(s.select(method, 100), {{2, 0}, {2, 1}, {2, 2}, {5, 0}}));
    }
    CHECK(test::matches(s.select(Strategy::routing, 13), {{2, 0}, {5, 1}}));
    CHECK(test::matches(s.select(Strategy::exact, 13), {{2, 1}, {5, 0}}));

    // Replacing two reservations and locking a cheap high-ranked expert.
    const Candidate group[]{
        {7, 0, .4, 3, 2}, {7, 1, .3, 3, 8}, {7, 2, .2, 3, 6},
        {7, 3, .05, 3, 4}, {7, 4, .05, 3, 3}
    };
    const LayerLimit fixed[]{{7, 3, 3}};
    UpgradeSelector constrained(group, fixed);
    CHECK(test::matches(constrained.select(Strategy::routing, 16), {{7, 0}, {7, 1}, {7, 2}}));
    CHECK(test::matches(constrained.select(Strategy::routing, 13), {{7, 0}, {7, 1}, {7, 4}}));
    CHECK(test::matches(constrained.select(Strategy::routing, 11), {{7, 0}, {7, 2}, {7, 4}}));

    const Candidate zero[]{{0, 0, 0, 1, 6}, {0, 1, 1, 0, 4}};
    const LayerLimit floor[]{{0, 1}};
    UpgradeSelector mandatory(zero, floor), optional(zero);
    CHECK(test::matches(mandatory.select(Strategy::exact, 10), {{0, 1}}));
    CHECK(optional.select(Strategy::exact, 10).promoted.empty());
}
