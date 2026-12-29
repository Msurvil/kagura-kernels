// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace telemetry {

inline constexpr std::array<unsigned, 5> percentiles{500, 900, 950, 990, 999}; // per mille
using Quantiles = std::array<std::uint64_t, percentiles.size()>;

namespace detail {
// Keep the leading one and seven more bits. The first 256 values are exact.
// Each extra shift contributes 128 consecutive sub-buckets to the flat array.
constexpr std::size_t bucket_index(std::uint64_t ns) noexcept {
    if (ns < 256) {
        return static_cast<std::size_t>(ns);
    }
    const auto shift = static_cast<unsigned>(std::bit_width(ns) - 8);
    return shift * 128u + static_cast<std::size_t>(ns >> shift);
}
} // namespace detail

class Histogram {
public:
    static constexpr std::uint64_t max_ns = 60'000'000'000ULL;
    static constexpr std::size_t bucket_count = detail::bucket_index(max_ns) + 1;
    using Counts = std::array<std::uint64_t, bucket_count>;

    // Saturate sample values to [1 ns, 60 s]. Counts never silently saturate.
    void record(std::uint64_t ns, std::uint64_t occurrences = 1);
    void merge(const Histogram& other);

    [[nodiscard]] std::uint64_t count() const noexcept { return count_; }
    [[nodiscard]] const Counts& counts() const noexcept { return counts_; }
    [[nodiscard]] std::uint64_t quantile_per_mille(unsigned p) const;
    [[nodiscard]] Quantiles quantiles() const noexcept;
    [[nodiscard]] bool operator==(const Histogram&) const = default;

    // Inclusive low endpoint of a nonzero bucket, used in the snapshot format.
    [[nodiscard]] static std::uint64_t lower_ns(std::size_t index);

private:
    std::uint64_t count_ = 0;
    Counts counts_{};
};

} // namespace telemetry
