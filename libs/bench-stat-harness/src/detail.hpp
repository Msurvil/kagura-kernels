#pragma once

#include "bench_stat/report.hpp"

namespace bench_stat::detail {

void validate_report(const Report& report);
std::string_view label(Verdict verdict);
std::string_view label(FilterMode filter);

} // namespace bench_stat::detail
