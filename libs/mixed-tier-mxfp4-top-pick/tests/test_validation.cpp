#include "check.hpp"

#include <limits>

using namespace mxfp4;

int main() {
    UpgradeSelector empty({});
    empty.prepare_exact(gib);
    for (auto method : strategies) {
        CHECK(empty.select(method, gib).promoted.empty());
        CHECK(empty.analyze(method, gib).worst_regret == 0);
    }

    constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
    constexpr auto inf = std::numeric_limits<double>::infinity();
    for (const Candidate& bad : {
            Candidate{0, 0, nan, 1, 1}, Candidate{0, 0, -1, 1, 1}, Candidate{0, 0, 1.001, 1, 1},
            Candidate{0, 0, 1, -1, 1}, Candidate{0, 0, 1, inf, 1}, Candidate{0, 0, 1, 1, 0},
            Candidate{0, 0, 1, 1, 1, -1}, Candidate{0, 0, 1, 1, 1, nan},
            Candidate{0, 0, 1, 1, 1, {}, Interval{0, .5}},
            Candidate{0, 0, 1, 1, 1, {}, Interval{1, nan}}}) {
        CHECK(test::throws([&] { UpgradeSelector s(std::span(&bad, 1)); }));
    }
    const Candidate dup[]{{1, 1, .4, 0, 3}, {1, 1, .4, 1, 4}};
    CHECK(test::throws([&] { UpgradeSelector s(dup); }));
    const Candidate one[]{{0, 0, 1, 1, 1}};
    for (const LayerLimit limit : {LayerLimit{0, 2}, LayerLimit{0, 1, 0}, LayerLimit{5, 1}}) {
        CHECK(test::throws([&] { UpgradeSelector s(one, std::span(&limit, 1)); }));
    }
    const LayerLimit repeated[]{{0}, {0}};
    CHECK(test::throws([&] { UpgradeSelector s(one, repeated); }));
    UpgradeSelector small(one, {}, 1);
    CHECK(test::throws<std::length_error>([&] { small.prepare_exact(1); }));
    CHECK(small.select(Strategy::gradient, 1).bytes == 1);
    CHECK(test::throws([&] { (void)small.select(static_cast<Strategy>(-1), 0); }));

    constexpr auto top = std::numeric_limits<std::uint64_t>::max();
    const Candidate costly[]{
        {1, 0, 1, 5, top}, {2, 1, 1, 4, top - 1}, {3, 0, 1, 2, 1}
    };
    const LayerLimit impossible[]{{1, 1}, {3, 1}};
    CHECK(test::throws([&] { UpgradeSelector s(costly, impossible); }));
    UpgradeSelector large(costly);
    for (auto method : strategies) {
        CHECK(large.select(method, top).bytes == top);
    }
    CHECK(test::matches(large.select(Strategy::exact, top), {{2, 1}, {3, 0}}));
    CHECK(large.select(Strategy::exact, top - 1).kl_reduction == 4);
    CHECK(large.select(Strategy::exact, 1).kl_reduction == 2);

    // Four reachable costs despite a one-byte GCD. Growing past the memory
    // limit must leave the previously prepared workspace usable.
    const Candidate odd[]{{0, 0, .5, 2, 8000000}, {0, 1, .5, 4, 8000001}};
    UpgradeSelector narrow(odd, {}, 64);
    narrow.prepare_exact(8000001);
    CHECK(test::throws<std::length_error>([&] { narrow.prepare_exact(16000001); }));
    CHECK(test::matches(narrow.select(Strategy::exact, 8000001), {{0, 1}}));

    constexpr auto huge = std::numeric_limits<double>::max();
    const Candidate overflow[]{{0, 0, 1, huge, 1}, {1, 0, 1, huge, 1}};
    UpgradeSelector scores(overflow);
    for (auto method : strategies) {
        CHECK(test::throws<std::overflow_error>([&] { (void)scores.select(method, 2); }));
        CHECK(scores.select(method, 1).kl_reduction == huge);
    }
}
