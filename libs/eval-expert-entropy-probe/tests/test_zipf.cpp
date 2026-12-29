#include "check.hpp"
#include "entropy_probe/analysis.hpp"

#include <array>

int main() {
    using entropy_probe::Count;
    constexpr std::size_t width = 256;
    entropy_probe::Probe probe(1, width);
    entropy_probe::Analyzer analyzer(width);
    for (double alpha : {0.25, 0.7, 1.0, 1.35, 2.1}) {
        for (std::size_t active : {2u, 79u, 256u}) {
            std::array<Count, width> bins{};
            for (std::size_t rank = 1; rank <= active; ++rank) {
                // A permutation separates the expert ID from its fitted rank.
                bins[rank * 53 % width] = static_cast<Count>(
                    std::round(1e10 / std::pow(static_cast<double>(rank), alpha)));
            }
            probe.clear();
            CHECK(probe.add_histogram(0, bins));
            const auto stats = analyzer.analyze(probe, 0).value();
            CHECK(stats.zipf && stats.zipf->r_squared);
            CHECK(std::abs(stats.zipf->alpha - alpha) < 0.05);
            CHECK(*stats.zipf->r_squared > 0.99999 && *stats.zipf->r_squared <= 1.0);
        }
    }

    entropy_probe::Probe sparse(1, 5);
    entropy_probe::Analyzer sparse_analyzer(5);
    CHECK(sparse.add_histogram(0, std::array<Count, 5>{0, 5, 0, 20, 0}));
    const auto exact = sparse_analyzer.analyze(sparse, 0).value();
    CHECK(test::close(exact.zipf.value().alpha, 2.0));
    CHECK(test::close(exact.zipf->r_squared.value(), 1.0));
    CHECK(sparse.add_histogram(0, std::array<Count, 5>{0, 15, 0, 0, 0}));
    const auto tied = sparse_analyzer.analyze(sparse, 0).value();
    CHECK(tied.zipf && tied.zipf->alpha == 0.0 && !tied.zipf->r_squared);
}
