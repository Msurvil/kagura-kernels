// SPDX-License-Identifier: MIT
#include "telemetry/histogram.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace telemetry {
namespace {

void check_sum(std::uint64_t a, std::uint64_t b) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) {
        throw std::overflow_error("histogram count overflow");
    }
}

// Nearest rank, ceil(p * n / 1000), without overflowing even for UINT64_MAX.
std::uint64_t rank(std::uint64_t n, unsigned p) noexcept {
    return (n / 1000) * p + ((n % 1000) * p + 999) / 1000;
}

std::uint64_t midpoint(std::size_t index) noexcept {
    const auto low = Histogram::lower_ns(index);
    const auto high = index + 1 == Histogram::bucket_count
                        ? Histogram::max_ns : Histogram::lower_ns(index + 1) - 1;
    return low + (high - low) / 2;
}

} // namespace

void Histogram::record(std::uint64_t ns, std::uint64_t occurrences) {
    const auto index = detail::bucket_index(std::clamp(ns, std::uint64_t{1}, max_ns));
    check_sum(count_, occurrences);
    counts_[index] += occurrences;
    count_ += occurrences;
}

void Histogram::merge(const Histogram& other) {
    check_sum(count_, other.count_);
    for (std::size_t i = 1; i < bucket_count; ++i) {
        counts_[i] += other.counts_[i];
    }
    count_ += other.count_;
}

std::uint64_t Histogram::lower_ns(std::size_t index) {
    if (index == 0 || index >= bucket_count) {
        throw std::out_of_range("invalid histogram bucket");
    }
    if (index < 256) {
        return index;
    }
    const auto shift = index / 128 - 1;
    return static_cast<std::uint64_t>(128 + index % 128) << shift;
}

std::uint64_t Histogram::quantile_per_mille(unsigned p) const {
    if (p == 0 || p > 1000) {
        throw std::out_of_range("quantile must be in [1, 1000] per mille");
    }
    auto remaining = rank(count_, p);
    for (std::size_t i = 1; remaining && i < bucket_count; ++i) {
        if (counts_[i] >= remaining) {
            return midpoint(i);
        }
        remaining -= counts_[i];
    }
    return 0;
}

Quantiles Histogram::quantiles() const noexcept {
    Quantiles result{};
    if (!count_) {
        return result;
    }
    std::uint64_t seen = 0;
    std::size_t next = 0;
    auto target = rank(count_, percentiles[next]);
    for (std::size_t i = 1; i < bucket_count; ++i) {
        seen += counts_[i];
        while (seen >= target) {
            result[next] = midpoint(i);
            if (++next == result.size()) {
                return result;
            }
            target = rank(count_, percentiles[next]);
        }
    }
    return result;
}

} // namespace telemetry
