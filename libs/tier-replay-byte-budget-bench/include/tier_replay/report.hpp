#pragma once

#include "tier_replay/cache.hpp"

#include <string>
#include <vector>

namespace tier_replay {

struct SummaryRow {
    std::string workload;
    std::string policy;
    ReplayMetrics metrics;
};

std::string summary_csv(const std::vector<SummaryRow>& rows);
std::string summary_markdown(const std::vector<SummaryRow>& rows);

} // namespace tier_replay
