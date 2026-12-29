// SPDX-License-Identifier: MIT
#include "quant_calibration_stats.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace qcs {
namespace {

void check_count(std::uint64_t current, std::uint64_t incoming) {
    if (incoming > std::numeric_limits<std::uint64_t>::max() - current) {
        throw std::overflow_error("observer count overflow");
    }
}

void combine(RangeStats& dest, const RangeStats& src) {
    if (!src.count) return;
    if (!dest.count) {
        dest = src;
        return;
    }
    dest.count += src.count;
    dest.min = std::min(dest.min, src.min);
    dest.max = std::max(dest.max, src.max);
    dest.absmax = std::max(dest.absmax, src.absmax);
}

RangeStats range_of(std::span<const float> values) {
    float low = values.front();
    float high = low;
    for (float v : values) {
        if (!std::isfinite(v)) throw std::invalid_argument("expected finite samples");
        low = std::min(low, v);
        high = std::max(high, v);
    }
    return {values.size(), low, high, std::max(std::abs(low), std::abs(high))};
}

// Both widths are powers of two. A shift of 11 collapses every old bin to bin 0.
void add_bins(HistogramObserver::Bins& dest, double width,
              const HistogramObserver::Bins& src, double old_width) {
    const int shift = old_width == 0 ? 11 : std::min(11, std::ilogb(width) - std::ilogb(old_width));
    for (std::size_t i = 0; i < src.size(); ++i) dest[i >> shift] += src[i];
}

std::uint64_t rank_of(std::uint64_t count, double probability) {
    if (!count) throw std::logic_error("empty histogram");
    if (!(probability >= 0 && probability <= 1)) throw std::invalid_argument("invalid probability");
    const double n = static_cast<double>(count);
    const double rank = std::ceil(n * probability);
    if (rank >= n) return count;
    return std::max<std::uint64_t>(1, static_cast<std::uint64_t>(rank));
}

} // namespace

AbsMaxObserver::AbsMaxObserver(std::size_t channels, std::size_t group_size)
    : channels_(channels), group_size_(group_size) {
    if (!channels || !group_size) throw std::invalid_argument("zero channel or group size");
    stats_.resize(1 + (channels - 1) / group_size);
}

AbsMaxObserver AbsMaxObserver::per_channel(std::size_t channels) {
    return {channels, 1};
}

AbsMaxObserver AbsMaxObserver::per_group(std::size_t channels, std::size_t group_size) {
    return {channels, group_size};
}

void AbsMaxObserver::update(std::span<const float> values) {
    if (values.empty()) return;
    if (values.size() % channels_) throw std::invalid_argument("incomplete channel row");
    const auto rows = values.size() / channels_;
    check_count(stats_[0].count, rows * std::min(channels_, group_size_));
    if (stats_.size() == 1) {
        combine(stats_[0], range_of(values));
        return;
    }

    // Validate before committing changes to any channel.
    for (float v : values) {
        if (!std::isfinite(v)) throw std::invalid_argument("expected finite samples");
    }
    for (std::size_t start = 0; start < values.size(); start += channels_) {
        for (std::size_t g = 0; g < stats_.size(); ++g) {
            auto& s = stats_[g];
            const auto first = g * group_size_;
            const auto length = std::min(group_size_, channels_ - first);
            const auto* data = values.data() + start + first;
            if (!s.count) s.min = s.max = data[0];
            for (std::size_t j = 0; j < length; ++j) {
                s.min = std::min(s.min, data[j]);
                s.max = std::max(s.max, data[j]);
            }
            s.count += length;
        }
    }
    for (auto& s : stats_) s.absmax = std::max(std::abs(s.min), std::abs(s.max));
}

void AbsMaxObserver::merge(const AbsMaxObserver& other) {
    if (channels_ != other.channels_ || group_size_ != other.group_size_) {
        throw std::invalid_argument("incompatible observer shapes");
    }
    check_count(stats_[0].count, other.stats_[0].count);
    for (std::size_t i = 0; i < stats_.size(); ++i) combine(stats_[i], other.stats_[i]);
}

void AbsMaxObserver::reset() noexcept {
    std::fill(stats_.begin(), stats_.end(), RangeStats{});
}

void HistogramObserver::grow(double width) {
    if (width <= width_) return;
    if (count_) {
        Bins rebinned{};
        add_bins(rebinned, width, bins_, width_);
        bins_ = rebinned;
    }
    width_ = width;
}

void HistogramObserver::update(std::span<const float> values) {
    if (values.empty()) return;
    check_count(count_, values.size());
    const auto peak = range_of(values).absmax;
    if (mode_ == HistogramMode::Exact) {
        if (values.size() > magnitudes_.max_size() - magnitudes_.size()) {
            throw std::length_error("too many exact samples");
        }
        const auto start = magnitudes_.size();
        magnitudes_.resize(start + values.size());
        for (std::size_t i = 0; i < values.size(); ++i) magnitudes_[start + i] = std::abs(values[i]);
    }
    if (peak > max_) {
        max_ = peak;
        // The upper edge is strictly above max_, even at an exact power of two.
        grow(std::ldexp(1.0, std::ilogb(peak) + 1) / bin_count);
    }
    if (width_ == 0) {
        bins_[0] += values.size();
    } else {
        const double inv_width = 1 / width_;
        for (float v : values) ++bins_[static_cast<std::size_t>(std::abs(v) * inv_width)];
    }
    count_ += values.size();
}

void HistogramObserver::merge(const HistogramObserver& other) {
    if (mode_ != other.mode_) throw std::invalid_argument("incompatible histogram modes");
    check_count(count_, other.count_);
    if (!other.count_) return;
    if (this == &other) {
        merge(HistogramObserver(other));
        return;
    }
    magnitudes_.insert(magnitudes_.end(), other.magnitudes_.begin(), other.magnitudes_.end());
    grow(other.width_);
    add_bins(bins_, width_, other.bins_, other.width_);
    count_ += other.count_;
    max_ = std::max(max_, other.max_);
}

void HistogramObserver::reset() noexcept {
    bins_.fill(0);
    count_ = 0;
    width_ = max_ = 0;
    magnitudes_.clear();
}

float HistogramObserver::quantile(double probability) const {
    if (mode_ != HistogramMode::Exact) throw std::logic_error("exact quantiles require Exact mode");
    const auto rank = rank_of(count_, probability);
    if (rank == count_) return max_;
    auto samples = magnitudes_;
    auto nth = samples.begin() + static_cast<std::ptrdiff_t>(rank - 1);
    std::nth_element(samples.begin(), nth, samples.end());
    return *nth;
}

double HistogramObserver::bin_upper_quantile(double probability) const {
    auto remaining = rank_of(count_, probability);
    for (std::size_t i = 0; i < bin_count; ++i) {
        if (bins_[i] >= remaining) {
            return std::min(static_cast<double>(i + 1) * width_, static_cast<double>(max_));
        }
        remaining -= bins_[i];
    }
    return max_;
}

double HistogramObserver::kl_threshold(std::size_t quantized_bins) const {
    if (!count_) throw std::logic_error("empty histogram");
    if (!quantized_bins || quantized_bins > bin_count) throw std::invalid_argument("invalid bin count");
    std::size_t occupied = bin_count;
    while (!bins_[occupied - 1]) --occupied;
    if (occupied <= quantized_bins) return max_;

    // P folds discarded mass into the last retained bin. Build Q from the
    // original in-range counts so the shortest candidate is not trivially exact.
    const double total = static_cast<double>(count_);
    double best = std::numeric_limits<double>::infinity();
    std::size_t best_end = occupied;
    std::uint64_t retained = 0;
    for (std::size_t end = 1; end <= occupied; ++end) {
        retained += bins_[end - 1];
        if (end < quantized_bins || !bins_[end - 1]) continue;
        double divergence = 0;
        for (std::size_t k = 0; k < quantized_bins; ++k) {
            const auto begin = k * end / quantized_bins;
            const auto stop = (k + 1) * end / quantized_bins;
            std::uint64_t mass = 0;
            std::size_t nonempty = 0;
            for (auto i = begin; i < stop; ++i) {
                mass += bins_[i];
                nonempty += bins_[i] != 0;
            }
            if (!mass) continue;
            const double q = static_cast<double>(mass) / static_cast<double>(retained)
                             / static_cast<double>(nonempty);
            for (auto i = begin; i < stop; ++i) {
                if (!bins_[i]) continue;
                const auto tail = i + 1 == end ? count_ - retained : 0;
                const double p = static_cast<double>(bins_[i] + tail) / total;
                divergence += p * std::log(p / q);
            }
        }
        if (divergence <= best) {
            best = divergence;
            best_end = end;
        }
    }
    return std::min(static_cast<double>(max_), static_cast<double>(best_end) * width_);
}

} // namespace qcs
