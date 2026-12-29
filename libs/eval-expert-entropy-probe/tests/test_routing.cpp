#include "check.hpp"
#include "entropy_probe/analysis.hpp"

#include <algorithm>
#include <array>

int main() {
    using entropy_probe::Count;
    using entropy_probe::Phase;
    using Bins = std::array<Count, 4>;
    entropy_probe::Probe split(3, 4, true);
    CHECK(split.layers() == 3 && split.experts() == 4 && split.split_phases());
    CHECK(split.record(1, 3, Phase::prefill, 4));
    CHECK(split.record(1, 1, Phase::prefill));
    CHECK(split.add_histogram(1, Bins{1, 2, 0, 3}, Phase::decode));
    CHECK(split.record(1, 1, Phase::decode, 0));
    CHECK(split.total(0) == 0 && split.total(2) == 0);
    CHECK(split.total(1) == 11);
    CHECK(split.total(1, Phase::prefill) == 5);
    CHECK(split.total(1, Phase::decode) == 6);
    CHECK(std::ranges::equal(split.counts(1), Bins{1, 3, 0, 7}));
    CHECK(std::ranges::equal(split.counts(1, Phase::prefill), Bins{0, 1, 0, 4}));
    CHECK(std::ranges::equal(split.counts(1, Phase::decode), Bins{1, 2, 0, 3}));

    entropy_probe::Analyzer analyzer(4);
    CHECK(test::close(analyzer.analyze(split, 1, Phase::prefill)->top1_share, 0.8));
    CHECK(test::close(analyzer.analyze(split, 1, Phase::decode)->top1_share, 0.5));
    CHECK(test::close(analyzer.analyze(split, 1)->top1_share, 7.0 / 11.0));
    CHECK(split.add_histogram(1, split.counts(1), Phase::decode));
    CHECK(split.total(1) == 22 && split.total(1, Phase::decode) == 17);
    CHECK(std::ranges::equal(split.counts(1, Phase::decode), Bins{2, 5, 0, 10}));

    entropy_probe::Probe aggregate(1, 4);
    CHECK(!aggregate.split_phases());
    CHECK(aggregate.add_histogram(0, split.counts(1, Phase::decode), Phase::decode));
    CHECK(aggregate.add_histogram(0, split.counts(1, Phase::prefill), Phase::prefill));
    CHECK(std::ranges::equal(aggregate.counts(0), split.counts(1)));
    CHECK(aggregate.record(0, 2, Phase::prefill));
    CHECK(aggregate.total(0) == 23 && aggregate.counts(0)[2] == 1);

    split.clear();
    for (Phase phase : {Phase::all, Phase::prefill, Phase::decode}) {
        CHECK(split.total(1, phase) == 0);
        CHECK(std::ranges::equal(split.counts(1, phase), Bins{}));
        CHECK(!analyzer.analyze(split, 1, phase));
        CHECK(analyzer.dead_experts().empty());
    }
}
