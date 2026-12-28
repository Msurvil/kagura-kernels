// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <locale>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>

namespace telemetry {

struct HistogramSummary {
    std::uint64_t count, min, max;
    double mean;
    std::uint64_t p50, p90, p95, p99, p999;
    std::uint64_t clamped_low, clamped_high;

    bool operator==(const HistogramSummary&) const = default;

    [[nodiscard]] std::string to_json() const { return format(true); }
    [[nodiscard]] std::string to_text() const { return format(false); }

private:
    std::string format(bool json) const {
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << std::setprecision(std::numeric_limits<double>::max_digits10);
        if (json) {
            out << "{\"count\":";
        } else {
            out << "count=";
        }
        out << count;
        const auto field = [&](const char* name, auto value) {
            if (json) {
                out << ",\"" << name << "\":";
            } else {
                out << ' ' << name << '=';
            }
            out << value;
        };
        field("min", min);
        field("max", max);
        field("mean", mean);
        field("p50", p50);
        field("p90", p90);
        field("p95", p95);
        field("p99", p99);
        field("p99.9", p999);
        field("clamped_low", clamped_low);
        field("clamped_high", clamped_high);
        if (json) {
            out << '}';
        }
        return out.str();
    }
};

// Single-writer histogram. Use external synchronization for concurrent reads.
class HdrHistogram {
    using Value = std::uint64_t;
    static constexpr Value default_high = 60'000'000'000ULL;

    // With S = 2^bits, the first 2*S values have unit resolution. Each
    // subsequent factor of two contributes S bins of twice the previous width.
    static constexpr std::size_t index_of(Value value, int bits) noexcept {
        const int shift = 63 - std::countl_zero(value | (Value{1} << bits)) - bits;
        return (static_cast<std::size_t>(shift) << bits)
             + static_cast<std::size_t>(value >> shift);
    }

    static constexpr int precision(unsigned digits) {
        switch (digits) {
        case 1: return 6;
        case 2: return 9;
        case 3: return 10;
        default: throw std::invalid_argument("significant_digits must be in [1,3]");
        }
    }

public:
    [[nodiscard]] static constexpr std::size_t required_buckets(
        Value lowest_value = 1, Value highest_value = default_high,
        unsigned significant_digits = 3) {
        if (lowest_value > highest_value) {
            throw std::invalid_argument("inverted histogram range");
        }
        const int bits = precision(significant_digits);
        return index_of(highest_value, bits) - index_of(lowest_value, bits) + 1;
    }

    HdrHistogram() : HdrHistogram(1) {}

    explicit HdrHistogram(Value lowest_value, Value highest_value = default_high,
                          unsigned significant_digits = 3)
        : low_(lowest_value), high_(highest_value), bits_(precision(significant_digits)),
          first_(index_of(low_, bits_)),
          owned_(std::make_unique<Value[]>(required_buckets(low_, high_, significant_digits))),
          buckets_(owned_.get(), required_buckets(low_, high_, significant_digits)) {}

    // The caller retains exclusive storage for the lifetime of this histogram.
    explicit HdrHistogram(std::span<Value> storage, Value lowest_value = 1,
                          Value highest_value = default_high, unsigned significant_digits = 3)
        : low_(lowest_value), high_(highest_value), bits_(precision(significant_digits)),
          first_(index_of(low_, bits_)) {
        const auto size = required_buckets(low_, high_, significant_digits);
        if (storage.size() < size) {
            throw std::invalid_argument("insufficient histogram storage");
        }
        buckets_ = storage.first(size);
        std::fill(buckets_.begin(), buckets_.end(), Value{0});
    }

    HdrHistogram(const HdrHistogram&) = delete;
    HdrHistogram& operator=(const HdrHistogram&) = delete;

    // Out-of-range samples contribute their clamped value to all statistics.
    // A full 64-bit count rejects the observation without changing any state.
    bool record(Value value) noexcept {
        if (count_ == limit) {
            return false;
        }
        if (value < low_) {
            ++clamped_low_;
            value = low_;
        } else if (value > high_) {
            ++clamped_high_;
            value = high_;
        }
        ++buckets_[index_of(value, bits_) - first_];
        ++count_;
        min_ = (std::min)(min_, value);
        max_ = (std::max)(max_, value);
        add_sum(value, 0);
        return true;
    }

    bool merge(const HdrHistogram& other) noexcept {
        if (low_ != other.low_ || high_ != other.high_ || bits_ != other.bits_ ||
            other.count_ > limit - count_) {
            return false;
        }
        for (std::size_t i = 0; i < buckets_.size(); ++i) {
            buckets_[i] += other.buckets_[i];
        }
        count_ += other.count_;
        min_ = (std::min)(min_, other.min_);
        max_ = (std::max)(max_, other.max_);
        add_sum(other.sum_low_, other.sum_high_);
        clamped_low_ += other.clamped_low_;
        clamped_high_ += other.clamped_high_;
        return true;
    }

    [[nodiscard]] Value count() const noexcept { return count_; }
    [[nodiscard]] Value min() const noexcept { return count_ ? min_ : 0; }
    [[nodiscard]] Value max() const noexcept { return max_; }
    [[nodiscard]] Value clamped_low() const noexcept { return clamped_low_; }
    [[nodiscard]] Value clamped_high() const noexcept { return clamped_high_; }
    [[nodiscard]] double mean() const noexcept {
        if (!count_) {
            return 0;
        }
        return (static_cast<double>(sum_high_) * 0x1p64 + static_cast<double>(sum_low_))
             / static_cast<double>(count_);
    }

    [[nodiscard]] Value quantile(double q) const {
        if (!(q >= 0 && q <= 1)) {
            throw std::invalid_argument("quantile must be in [0,1]");
        }
        if (!count_ || q == 0) {
            return min();
        }
        const auto rank = nearest_rank(q);
        if (rank <= 1) {
            return min_;
        }
        if (rank >= count_) {
            return max_;
        }
        Value cumulative = 0;
        for (std::size_t i = 0; i < buckets_.size(); ++i) {
            cumulative += buckets_[i];
            if (cumulative >= rank) {
                const auto index = first_ + i;
                const auto block = index >> bits_;
                const auto shift = block == 0 ? 0 : block - 1;
                const auto base = static_cast<Value>(index - (shift << bits_)) << shift;
                const auto midpoint = base + ((Value{1} << shift) >> 1);
                return std::clamp(midpoint, min_, max_);
            }
        }
        return max_;
    }

    [[nodiscard]] HistogramSummary summary() const {
        return {count(), min(), max(), mean(), quantile(0.50), quantile(0.90),
                quantile(0.95), quantile(0.99), quantile(0.999), clamped_low_, clamped_high_};
    }
    [[nodiscard]] std::string to_json() const { return summary().to_json(); }
    [[nodiscard]] std::string to_text() const { return summary().to_text(); }

private:
    static constexpr Value limit = (std::numeric_limits<Value>::max)();

    // A two-word sum is exact for up to UINT64_MAX observations, including
    // on platforms without a native unsigned 128-bit integer.
    void add_sum(Value low, Value high) noexcept {
        sum_low_ += low;
        sum_high_ += high + static_cast<Value>(sum_low_ < low);
    }

    Value nearest_rank(double q) const noexcept {
        // Exact ceil(count * k / 1000) for decimal thousandths, even when the
        // count exceeds double's integer precision or the product would wrap.
        const auto k = static_cast<Value>(q * 1000 + 0.5);
        if (q == static_cast<double>(k) / 1000) {
            return (count_ / 1000) * k + ((count_ % 1000) * k + 999) / 1000;
        }
        const auto rank = std::ceil(q * static_cast<double>(count_));
        return rank >= 0x1p64 ? count_ : static_cast<Value>(rank);
    }

    const Value low_, high_;
    const int bits_;
    const std::size_t first_;
    std::unique_ptr<Value[]> owned_;
    std::span<Value> buckets_;
    Value count_{0}, min_{limit}, max_{0};
    Value sum_low_{0}, sum_high_{0};
    Value clamped_low_{0}, clamped_high_{0};
};

} // namespace telemetry
