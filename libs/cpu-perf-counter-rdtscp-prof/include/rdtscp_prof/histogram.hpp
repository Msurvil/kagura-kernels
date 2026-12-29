#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace rdtscp_prof {

// A log-linear histogram in integer ticks. The first 128 values are exact.
// Each successive power-of-two interval has 64 bins of equal width.
class HdrHistogram {
    static constexpr unsigned bits = 6;
    static constexpr unsigned bands = 1u << bits;

public:
    static constexpr std::size_t bin_count = (65 - bits) * bands;

    bool record(std::uint64_t value) noexcept {
        if (count_ == std::numeric_limits<std::uint64_t>::max()) {
            return false;
        }
        const unsigned shift = static_cast<unsigned>(std::bit_width(value | bands)) - bits - 1;
        const auto index = (shift << bits) + static_cast<unsigned>(value >> shift);
        ++bins_[index];
        ++count_;
        sum_low_ += value;
        sum_high_ += sum_low_ < value;
        if (value > maximum_) {
            maximum_ = value;
        }
        if (value < minimum_) {
            minimum_ = value;
        }
        return true;
    }

    [[nodiscard]] std::uint64_t count() const noexcept { return count_; }
    [[nodiscard]] std::uint64_t max() const noexcept { return maximum_; }
    [[nodiscard]] double total() const noexcept {
        // Keep both words exact across merges. Round only for reporting.
        return static_cast<double>(sum_high_) * 0x1p64 + static_cast<double>(sum_low_);
    }

    // Nearest rank, clamped at the observed extrema for 0 and 100.
    [[nodiscard]] std::uint64_t percentile(unsigned percent) const noexcept;

    [[nodiscard]] bool can_merge(const HdrHistogram& other) const noexcept {
        return other.count_ <= std::numeric_limits<std::uint64_t>::max() - count_;
    }
    bool merge(const HdrHistogram& other) noexcept;
    bool operator==(const HdrHistogram&) const = default;

private:
    std::array<std::uint64_t, bin_count> bins_{};
    std::uint64_t count_{};
    std::uint64_t sum_low_{};
    std::uint64_t sum_high_{};
    std::uint64_t maximum_{};
    std::uint64_t minimum_ = std::numeric_limits<std::uint64_t>::max();
};

} // namespace rdtscp_prof
