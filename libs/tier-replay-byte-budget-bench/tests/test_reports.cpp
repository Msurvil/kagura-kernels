#include "tier_replay/report.hpp"
#include <cassert>
#include <string>

using namespace tier_replay;

int main() {
    ReplayMetrics metrics;
    metrics.requests = 2; metrics.hits = 1; metrics.byte_hits = 4;
    metrics.requested_bytes = 10; metrics.fetched_bytes = 6; metrics.evictions = 1; metrics.transfer_seconds = 0.5;
    const std::vector<SummaryRow> rows{{"demo", "LRU", metrics}};
    const auto csv = summary_csv(rows);
    const auto markdown = summary_markdown(rows);
    assert(csv.find("workload,policy") == 0);
    assert(csv.find("demo,LRU") != std::string::npos);
    assert(markdown.find("| Workload | Policy") == 0);
    assert(markdown.find("|demo|LRU|") != std::string::npos);
    return 0;
}
