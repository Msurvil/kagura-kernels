#include "rdtscp_prof/histogram.hpp"

#include <algorithm>

namespace rdtscp_prof {

std::uint64_t HdrHistogram::percentile(unsigned percent) const noexcept {
    if (count_ == 0 || percent >= 100) {
        return maximum_;
    }
    if (percent == 0) {
        return minimum_;
    }
    // Compute ceil(count * percent / 100) without overflowing the product.
    auto rank = count_ / 100 * percent + (count_ % 100 * percent + 99) / 100;
    for (std::size_t i = 0; i < bins_.size(); ++i) {
        if (rank > bins_[i]) {
            rank -= bins_[i];
            continue;
        }
        if (i < 2 * bands) {
            return i;
        }
        const auto shift = (i >> bits) - 1;
        const auto lower = static_cast<std::uint64_t>(bands + i % bands) << shift;
        const auto midpoint = lower + ((std::uint64_t{1} << shift) - 1) / 2;
        return std::clamp(midpoint, minimum_, maximum_);
    }
    return maximum_;
}

bool HdrHistogram::merge(const HdrHistogram& other) noexcept {
    if (!can_merge(other)) {
        return false;
    }
    for (std::size_t i = 0; i < bins_.size(); ++i) {
        bins_[i] += other.bins_[i];
    }
    count_ += other.count_;
    const auto low = other.sum_low_;
    sum_low_ += low;
    sum_high_ += other.sum_high_ + (sum_low_ < low);
    maximum_ = std::max(maximum_, other.maximum_);
    minimum_ = std::min(minimum_, other.minimum_);
    return true;
}

} // namespace rdtscp_prof
