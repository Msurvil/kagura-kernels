#include "synthetic.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>

int main() {
    using namespace trace_dedup;
    using Clock = std::chrono::steady_clock;
    using Seconds = std::chrono::duration<double>;

    const auto data = synthetic::generate(2048, true);
    const auto traces = synthetic::views(data);
    std::size_t bytes = 0;
    for (const auto& t : traces) bytes += t.text.size();

    const ClusterSplitter splitter;
    struct Run {
        double seconds{};
        double lsh_seconds{};
    };
    std::array<Run, 5> runs{};
    Statistics stats{};
    std::size_t groups = 0, violations = 0, largest = 0;
    std::array<std::size_t, 3> kept{};
    for (auto& run : runs) {
        const auto start = Clock::now();
        const auto result = splitter.split(traces);
        const auto end = Clock::now();
        stats = result.detection.stats;
        run = {Seconds(end - start).count(), Seconds(stats.lsh_time).count()};

        violations += synthetic::leaks(traces, result);
        groups = result.groups;
        std::vector<std::size_t> sizes(traces.size());
        for (auto rep : result.detection.cluster_of) largest = std::max(largest, ++sizes[rep]);
        kept.fill(0);
        for (auto rep : result.representatives) ++kept[static_cast<std::size_t>(result.partition[rep])];
    }
    std::sort(runs.begin(), runs.end(), [](auto a, auto b) { return a.seconds < b.seconds; });
    const auto median = runs[runs.size() / 2];
    const auto mb = static_cast<double>(bytes) / 1e6;
    const auto unique = static_cast<double>(traces.size() - stats.exact_duplicates);
    std::cout << std::fixed << std::setprecision(3)
              << "documents=" << traces.size() << " input_MB=" << mb << " runs=" << runs.size()
              << " median_ms=" << median.seconds * 1e3 << " MB/s=" << mb / median.seconds << '\n'
              << "exact_duplicates=" << stats.exact_duplicates << " clusters=" << stats.clusters
              << " largest_cluster=" << largest << " groups=" << groups
              << " kept_train=" << kept[0] << " kept_val=" << kept[1] << " kept_test=" << kept[2]
              << " leakage=" << violations << '\n'
              << "lsh_ms=" << median.lsh_seconds * 1e3
              << " lsh_us_per_unique=" << median.lsh_seconds * 1e6 / unique
              << " lsh_candidates=" << stats.lsh_candidates << " lsh_matches=" << stats.lsh_matches
              << " prefix_candidates=" << stats.prefix_candidates
              << " prefix_matches=" << stats.prefix_matches << '\n';

    const auto q = synthetic::evaluate(64);
    std::cout << "quality_documents=256 brute_pairs=" << q.pairs << " positives=" << q.positives
              << " lsh_candidates=" << q.lsh_candidates << " verified_lsh=" << q.lsh_matches
              << " candidate_precision=" << q.candidate_precision()
              << " verified_precision=" << q.precision() << " lsh_recall=" << q.recall()
              << " recovered=" << q.prefix_matches << " misses=" << q.missed
              << " false_positives=" << q.spurious << " cluster_errors=" << q.wrong_clusters
              << " leakage=" << q.violations << '\n';
    return violations || q.violations || q.missed || q.spurious || q.wrong_clusters ||
           q.positives == 0 || q.recall() < 0.98 ? 1 : 0;
}
