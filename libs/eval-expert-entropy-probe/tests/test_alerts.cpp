#include "check.hpp"
#include "entropy_probe/analysis.hpp"

#include <algorithm>
#include <array>

int main() {
    using Bins = std::array<entropy_probe::Count, 5>;
    entropy_probe::Probe probe(3, 5);
    CHECK(probe.add_histogram(0, Bins{4, 80, 5, 0, 11}));
    CHECK(probe.add_histogram(1, Bins{5, 81, 5, 4, 5}));
    entropy_probe::Analyzer analyzer(5, {0.05, 0.8});
    const auto at_threshold = analyzer.analyze(probe, 0).value();
    CHECK(!at_threshold.collapsed && at_threshold.dead_count == 2);
    CHECK(std::ranges::equal(analyzer.dead_experts(), std::array<std::size_t, 2>{0, 3}));
    const auto above = analyzer.analyze(probe, 1).value();
    CHECK(above.collapsed && above.dead_count == 1);
    CHECK(analyzer.dead_experts()[0] == 3);
    CHECK(!analyzer.analyze(probe, 2));
    CHECK(analyzer.dead_experts().empty());

    entropy_probe::Analyzer disabled(5, {0.0, 1.0});
    CHECK(probe.record(2, 0));
    const auto silent = disabled.analyze(probe, 2).value();
    CHECK(!silent.collapsed && silent.dead_count == 0);
    entropy_probe::Analyzer sensitive(5, {1.0, 0.0});
    CHECK(sensitive.analyze(probe, 0)->dead_count == 5);
    const auto single = sensitive.analyze(probe, 2).value();
    CHECK(single.collapsed && single.dead_count == 4);
}
