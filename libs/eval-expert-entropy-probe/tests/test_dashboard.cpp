#include "check.hpp"
#include "entropy_probe/dashboard.hpp"

#include <algorithm>
#include <array>
#include <sstream>

int main() {
    using entropy_probe::Phase;
    using Bins = std::array<entropy_probe::Count, 4>;
    entropy_probe::Probe probe(4, 4, true);
    CHECK(probe.add_histogram(0, Bins{10, 10, 10, 10}, Phase::prefill));
    CHECK(probe.record(1, 0, Phase::prefill));
    CHECK(probe.add_histogram(2, Bins{1, 2, 0, 3}, Phase::prefill));
    CHECK(probe.add_histogram(3, Bins{97, 1, 1, 1}, Phase::decode));
    const auto report = entropy_probe::markdown_dashboard(probe, Phase::prefill);
    CHECK(report == entropy_probe::markdown_dashboard(probe, Phase::prefill));
    CHECK(report.starts_with("## Routing health (prefill)"));
    CHECK(report.find("| 0 | 40 | 1.3863 | 1.0000 | 4.0000 | 1.0000 |") != std::string::npos);
    CHECK(report.find("| 0.0000 | - | 0 | OK |") != std::string::npos);
    CHECK(report.find("| - | - | 3 | DEAD, COLLAPSE |") != std::string::npos);
    CHECK(report.find("| 1 | DEAD |") != std::string::npos);
    CHECK(report.find("| no data |") != std::string::npos);
    std::istringstream rows(report);
    std::size_t lines = 0;
    for (std::string line; std::getline(rows, line);) {
        if (line.starts_with('|')) {
            CHECK(std::count(line.begin(), line.end(), '|') == 15);
            ++lines;
        }
    }
    CHECK(lines == 6);
    const auto all = entropy_probe::markdown_dashboard(probe);
    CHECK(all.find("| 0 | COLLAPSE |") != std::string::npos);
    CHECK(all.find("no data") == std::string::npos);
    const auto muted = entropy_probe::markdown_dashboard(probe, Phase::all, {0, 1});
    CHECK(muted.find("DEAD") == std::string::npos && muted.find("COLLAPSE") == std::string::npos);
}
