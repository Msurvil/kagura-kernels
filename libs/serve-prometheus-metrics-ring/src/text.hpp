#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace prom_metrics::detail {

void validate_name(std::string_view name, bool label);
std::string escape(std::string_view text, bool escape_quotes);
void append_ticks(std::string& out, std::uint64_t ticks, unsigned decimals = 0, bool force_point = false);
void append_double(std::string& out, double value);

} // namespace prom_metrics::detail
