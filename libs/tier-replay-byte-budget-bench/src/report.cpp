#include "tier_replay/report.hpp"

#include <iomanip>
#include <sstream>

namespace tier_replay {

std::string summary_csv(const std::vector<SummaryRow>& rows) {
    std::ostringstream out;
    out << "workload,policy,requests,hits,hit_rate,byte_hit_rate,requested_bytes,fetched_bytes,evictions,transfer_seconds\n";
    out << std::fixed << std::setprecision(9);
    for (const auto& row : rows) {
        out << row.workload << ',' << row.policy << ',' << row.metrics.requests << ',' << row.metrics.hits << ','
            << row.metrics.hit_rate() << ',' << row.metrics.byte_hit_rate() << ',' << row.metrics.requested_bytes << ','
            << row.metrics.fetched_bytes << ',' << row.metrics.evictions << ',' << row.metrics.transfer_seconds << '\n';
    }
    return out.str();
}

std::string summary_markdown(const std::vector<SummaryRow>& rows) {
    std::ostringstream out;
    out << "| Workload | Policy | Requests | Hit rate | Byte hit rate | Fetched bytes | Evictions | Transfer seconds |\n";
    out << "|---|---|---:|---:|---:|---:|---:|---:|\n";
    out << std::fixed << std::setprecision(4);
    for (const auto& row : rows) {
        out << '|' << row.workload << '|' << row.policy << '|' << row.metrics.requests << '|'
            << row.metrics.hit_rate() << '|' << row.metrics.byte_hit_rate() << '|'
            << row.metrics.fetched_bytes << '|' << row.metrics.evictions << '|'
            << row.metrics.transfer_seconds << "|\n";
    }
    return out.str();
}

} // namespace tier_replay
