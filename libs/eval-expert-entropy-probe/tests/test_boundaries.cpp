#include "check.hpp"
#include "entropy_probe/analysis.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

int main() {
    using namespace entropy_probe;
    using Bins = std::array<Count, 2>;
    constexpr Count limit = std::numeric_limits<Count>::max();
    constexpr auto huge = std::numeric_limits<std::size_t>::max();
    constexpr auto bad_phase = static_cast<Phase>(42);
    CHECK(test::throws<std::invalid_argument>([] { Probe probe(0, 2); }));
    CHECK(test::throws<std::invalid_argument>([] { Probe probe(1, 0); }));
    CHECK(test::throws<std::length_error>([] { Probe probe(huge, 3, true); }));
    CHECK(test::throws<std::length_error>([] { Probe probe(1, huge); }));
    CHECK(test::throws<std::invalid_argument>([] { Analyzer analyzer(0); }));
    for (double invalid : {-0.01, 1.01, std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity()}) {
        CHECK(test::throws<std::invalid_argument>([&] { Analyzer a(2, {invalid, 0.5}); }));
        CHECK(test::throws<std::invalid_argument>([&] { Analyzer a(2, {0.1, invalid}); }));
    }

    Probe split(1, 2, true);
    Probe flat(1, 2);
    CHECK(!split.record(0, 1));
    CHECK(!split.record(1, 0, Phase::decode));
    CHECK(!split.record(0, huge, Phase::decode));
    CHECK(!split.record(0, 0, bad_phase));
    CHECK(!flat.record(0, 1, bad_phase));
    CHECK(!split.add_histogram(0, Bins{1, 2}));
    CHECK(!split.add_histogram(1, Bins{1, 2}, Phase::decode));
    CHECK(!split.add_histogram(0, {}, Phase::decode));
    CHECK(!flat.add_histogram(0, std::array<Count, 3>{1, 2, 3}));
    CHECK(!split.add_histogram(0, Bins{limit, 1}, Phase::prefill));
    CHECK(split.total(0) == 0 && flat.total(0) == 0);
    CHECK(split.record(0, 1, Phase::decode));
    CHECK(!split.add_histogram(0, Bins{limit - 1, 1}, Phase::prefill));
    CHECK(split.total(0) == 1 && split.total(0, Phase::prefill) == 0);
    CHECK(split.add_histogram(0, Bins{limit - 1, 0}, Phase::prefill));
    CHECK(!split.record(0, 1, Phase::decode));
    CHECK(split.record(0, 0, Phase::decode, 0));
    CHECK(split.total(0) == limit);
    CHECK(std::ranges::equal(split.counts(0), Bins{limit - 1, 1}));
    CHECK(std::ranges::equal(split.counts(0, Phase::decode), Bins{0, 1}));

    Analyzer analyzer(2);
    const auto skew = analyzer.analyze(split, 0).value();
    CHECK(skew.entropy > 0 && skew.entropy < 1e-16);
    CHECK(skew.zipf && std::isfinite(skew.zipf->alpha));
    Analyzer strict(2, {1.0, 1.0});
    CHECK(strict.analyze(split, 0)->dead_count == 2);
    CHECK(strict.analyze(split, 0, Phase::prefill)->dead_count == 1);
    CHECK(flat.add_histogram(0, Bins{limit / 2, limit / 2 + 1}));
    const auto close = analyzer.analyze(flat, 0).value();
    CHECK(close.cv > 0 && close.gini > 0 && close.zipf->alpha > 0);
    CHECK(test::close(close.zipf->r_squared.value(), 1.0));
    CHECK(test::throws<std::out_of_range>([&] { (void)flat.counts(1); }));
    CHECK(test::throws<std::out_of_range>([&] { (void)analyzer.analyze(flat, huge); }));
    CHECK(test::throws<std::invalid_argument>([&] { (void)split.total(0, bad_phase); }));
    CHECK(test::throws<std::invalid_argument>([&] { (void)flat.counts(0, Phase::prefill); }));
    CHECK(test::throws<std::invalid_argument>([&] { (void)analyzer.analyze(Probe(1, 3), 0); }));
    CHECK(test::throws<std::invalid_argument>([&] { (void)entropy_probe::compare(flat, Probe(2, 2), 0); }));
    CHECK(test::throws<std::invalid_argument>([&] { (void)entropy_probe::compare(flat, Probe(1, 3), 0); }));
    CHECK(test::throws<std::invalid_argument>([&] {
        (void)entropy_probe::compare(split, flat, 0, Phase::prefill);
    }));
}
