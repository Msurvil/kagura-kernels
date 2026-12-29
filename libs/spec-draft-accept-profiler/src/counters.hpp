#pragma once

#include "spec_draft/profiler.hpp"

#include <limits>

namespace spec_draft::detail {

inline double ratio(std::uint64_t numerator, std::uint64_t denominator) noexcept {
    return denominator ? static_cast<double>(numerator) / static_cast<double>(denominator) : 0.0;
}

// The destination has validated counters. Check the incoming time components
// separately because their sum may already exceed the integer range.
inline bool fits(const Totals& base, const Totals& extra) noexcept {
    constexpr auto limit = std::numeric_limits<std::uint64_t>::max();
    if (extra.drafted > limit - base.drafted ||
        extra.rounds > limit - base.committed() ||
        extra.accepted > limit - base.committed() - extra.rounds) {
        return false;
    }
    auto left = limit - base.time.total_us();
    for (const auto value : {extra.time.draft_us, extra.time.verify_us,
                             extra.time.io_us, extra.time.rollback_us}) {
        if (value > left) return false;
        left -= value;
    }
    return true;
}

// Rejections are bounded by rounds. Every bucket is a subset of the global totals.
inline void add(Totals& base, const Totals& extra) noexcept {
    base.rounds += extra.rounds;
    base.drafted += extra.drafted;
    base.accepted += extra.accepted;
    base.rejections += extra.rejections;
    base.time.draft_us += extra.time.draft_us;
    base.time.verify_us += extra.time.verify_us;
    base.time.io_us += extra.time.io_us;
    base.time.rollback_us += extra.time.rollback_us;
}

} // namespace spec_draft::detail
