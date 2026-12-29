#pragma once

#include "rank_dp/allocator.hpp"

namespace rank_dp {

// One record per module, in input order. Costs are derived from the ranks.
[[nodiscard]] std::string to_json(std::span<const Module> modules, std::span<const Rank> choices);
[[nodiscard]] std::string to_csv(std::span<const Module> modules, std::span<const Rank> choices);

} // namespace rank_dp
