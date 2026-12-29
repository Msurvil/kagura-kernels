#include "check.hpp"

using namespace mxfp4;

int main() {
    Candidate tied[]{{0, 0, .5, 2, 5}, {0, 1, .5, 2, 5}};
    UpgradeSelector s(tied);
    const Drift drift{32, 893, .2, .3};
    auto result = s.analyze(Strategy::gradient, 5, drift);
    CHECK(result.mean_jaccard == 18.0 / 32);
    CHECK(result.min_jaccard == 0);
    CHECK(test::near(result.worst_regret, 0.5186199511930015));
    CHECK(test::matches(s.select(Strategy::gradient, 5), {{0, 0}}));
    std::swap(tied[0], tied[1]);
    UpgradeSelector reversed(tied);
    for (auto method : {Strategy::gradient, Strategy::exact}) {
        const auto again = reversed.analyze(method, 5, drift);
        CHECK(again.mean_jaccard == result.mean_jaccard);
        CHECK(again.worst_regret == result.worst_regret);
    }
    const Candidate anchored[]{tied[0], tied[1], {1, 0, 1, 20, 5}};
    UpgradeSelector partial(anchored);
    const auto overlap = partial.analyze(Strategy::exact, 10, drift);
    CHECK(test::near(overlap.min_jaccard, 1.0 / 3.0));
    CHECK(overlap.mean_jaccard > overlap.min_jaccard && overlap.mean_jaccard < 1);
    const Candidate trap[]{
        {0, 0, 0.25, 48, 6}, {0, 1, 0.25, 36, 5}, {0, 2, 0.25, 36, 5}
    };
    UpgradeSelector greedy(trap);
    const Drift fixed{3, 1, 0, 0, 0};
    const auto gap = greedy.analyze(Strategy::gradient, 10, fixed);
    CHECK(gap.mean_jaccard == 1 && gap.min_jaccard == 1 && gap.worst_regret == 6);
    CHECK(greedy.analyze(Strategy::exact, 10, fixed).worst_regret == 0);
    for (const auto& c : {Candidate{0, 0, .5, 2, 5, .25},
                          Candidate{0, 0, .5, 2, 5, {}, Interval{1, 3}}}) {
        const Candidate noisy[]{c, {0, 1, .5, 2, 5}};
        UpgradeSelector with_metadata(noisy);
        const auto varied = with_metadata.analyze(Strategy::kld, 5, {32, 0, 0, 0});
        CHECK(varied.min_jaccard == 0 && varied.worst_regret > 0);
        CHECK(with_metadata.analyze(Strategy::kld, 5, fixed).mean_jaccard == 1);
    }
    const Candidate clipped[]{
        {1, 0, .5, 2, 1, 50, Interval{2, 2}}, {1, 1, .5, 2, 1}
    };
    UpgradeSelector ci(clipped);
    CHECK(ci.analyze(Strategy::exact, 1, {32, 0, 0, 0}).mean_jaccard == 1);
    CHECK(ci.analyze(Strategy::exact, 0).mean_jaccard == 1);
    CHECK(test::throws([&] { (void)s.analyze(Strategy::routing, 5, {0}); }));
    CHECK(test::throws([&] { (void)s.analyze(Strategy::routing, 5, {1, 0, -1}); }));
    CHECK(test::throws([&] { (void)s.analyze(Strategy::exact, 5, {1, 0, 0, 1.1}); }));
}
