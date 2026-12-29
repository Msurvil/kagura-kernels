#pragma once

#include <cstddef>

namespace draft_kv::detail {

// Advance by at most one window without overflowing start + distance.
constexpr std::size_t advance_slot(std::size_t start, std::size_t distance,
                                   std::size_t window) noexcept {
    const auto remaining = window - start;
    return distance < remaining ? start + distance : distance - remaining;
}

constexpr std::size_t distance_to(std::size_t start, std::size_t slot,
                                  std::size_t window) noexcept {
    return slot >= start ? slot - start : window - start + slot;
}

} // namespace draft_kv::detail
