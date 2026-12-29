#pragma once

#include <dpo/builder.hpp>

#include <algorithm>

namespace dpo::detail {

inline std::size_t margin_bin(double margin) noexcept {
    return static_cast<std::size_t>(
        std::upper_bound(margin_edges.begin(), margin_edges.end(), margin) - margin_edges.begin());
}

bool valid_utf8(std::string_view text) noexcept;
void summarize(std::span<const Pair> pairs, Diagnostics& diagnostics) noexcept;

} // namespace dpo::detail
