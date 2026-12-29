#include "detail.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

namespace ocs {
namespace {

struct Moments {
    double mean = 0;
    double sum_squared_delta = 0;

    void add(double sample, std::size_t count) noexcept {
        const double delta = sample - mean;
        mean += delta / static_cast<double>(count);
        sum_squared_delta += delta * (sample - mean);
    }
};

std::size_t check_spans(const Channels& channels, std::span<const float> dense,
                        std::span<const float> out, std::span<const float> bulk) {
    const auto cols = channels.columns();
    if (!cols || dense.empty() || dense.size() % cols ||
        out.size() != (dense.size() / cols) * channels.outlier_indices().size() ||
        bulk.size() != dense.size() - out.size() ||
        detail::overlaps(dense, out) || detail::overlaps(dense, bulk) ||
        detail::overlaps(out, bulk))
        throw std::invalid_argument("incompatible or overlapping channel spans");
    return dense.size() / cols;
}

} // namespace

Channels::Channels(std::size_t columns, std::span<const std::uint32_t> outliers) {
    detail::check_columns(columns);
    if (outliers.size() > columns) throw std::invalid_argument("too many outlier indices");
    outlier_.assign(outliers.begin(), outliers.end());
    std::sort(outlier_.begin(), outlier_.end());
    if ((!outlier_.empty() && outlier_.back() >= columns) ||
        std::adjacent_find(outlier_.begin(), outlier_.end()) != outlier_.end())
        throw std::invalid_argument("outlier indices must be unique and in range");

    bulk_.reserve(columns - outlier_.size());
    auto next = outlier_.begin();
    for (std::size_t j = 0; j < columns; ++j) {
        if (next != outlier_.end() && *next == j) ++next;
        else bulk_.push_back(static_cast<std::uint32_t>(j));
    }
}

std::vector<ChannelScore> score_channels(MatrixView samples, MatrixView activations) {
    detail::check_shape(samples);
    const auto d = samples.cols;
    const bool calibrated = activations.rows || activations.cols || !activations.data.empty();
    std::vector<double> energy(d, calibrated ? 0.0 : 1.0);
    if (calibrated) {
        detail::check_shape(activations);
        if (activations.cols != d) throw std::invalid_argument("calibration width mismatch");
        for (std::size_t i = 0; i < activations.rows; ++i) {
            for (std::size_t j = 0; j < d; ++j) {
                const double x = activations.data[i * d + j];
                if (!std::isfinite(x)) throw std::invalid_argument("nonfinite activation");
                energy[j] += x * x;
            }
        }
        for (auto& value : energy) value /= static_cast<double>(activations.rows);
    }

    std::vector<Moments> stats(d);
    std::vector<double> peaks(d);
    for (std::size_t i = 0; i < samples.rows; ++i) {
        for (std::size_t j = 0; j < d; ++j) {
            const double value = samples.data[i * d + j];
            if (!std::isfinite(value)) throw std::invalid_argument("nonfinite sample");
            stats[j].add(value, i + 1);
            peaks[j] = std::max(peaks[j], std::abs(value));
        }
    }

    Moments peak_stats;
    double sum_variance = 0;
    std::vector<ChannelScore> result(d);
    for (std::size_t j = 0; j < d; ++j) {
        peak_stats.add(peaks[j], j + 1);
        result[j].weighted_variance = stats[j].sum_squared_delta /
                                      static_cast<double>(samples.rows) * energy[j];
        sum_variance += result[j].weighted_variance;
    }
    const double mean_variance = sum_variance / static_cast<double>(d);
    const double sigma = std::sqrt(peak_stats.sum_squared_delta / static_cast<double>(d));
    auto sorted = peaks;
    std::sort(sorted.begin(), sorted.end());
    const double median = (sorted[(d - 1) / 2] + sorted[d / 2]) * 0.5;
    const double baseline = median > 0 ? median : peak_stats.mean;
    for (std::size_t j = 0; j < d; ++j) {
        auto& s = result[j];
        s.z_score = sigma > 0 ? (peaks[j] - peak_stats.mean) / sigma : 0;
        s.max_to_median = baseline > 0 ? peaks[j] / baseline : 1;
        const double relative = mean_variance > 0 ? std::sqrt(s.weighted_variance / mean_variance) : 0;
        s.score = std::max(0.0, s.z_score) + std::max(0.0, s.max_to_median - 1) +
                  std::max(0.0, relative - 1);
    }
    return result;
}

Channels select_channels(std::span<const ChannelScore> scores, Detection rule) {
    const auto d = scores.size();
    detail::check_columns(d);
    for (const auto& s : scores)
        if (!std::isfinite(s.score)) throw std::invalid_argument("nonfinite score");

    std::vector<std::uint32_t> indices;
    if (rule.selection == Selection::top_pct) {
        if (!(rule.top_pct >= 0 && rule.top_pct <= 100))
            throw std::invalid_argument("top_pct outside [0, 100]");
        const auto count = static_cast<std::size_t>(
            std::ceil(static_cast<double>(d) * rule.top_pct / 100.0));
        indices.resize(d);
        std::iota(indices.begin(), indices.end(), 0u);
        std::partial_sort(indices.begin(), indices.begin() + count, indices.end(),
                          [scores](auto a, auto b) {
            if (scores[a].score == scores[b].score) return a < b;
            return scores[a].score > scores[b].score;
        });
        indices.resize(count);
    } else if (rule.selection == Selection::threshold) {
        if (!(rule.tau >= 0 && std::isfinite(rule.tau)))
            throw std::invalid_argument("tau must be finite and nonnegative");
        for (std::size_t j = 0; j < d; ++j)
            if (scores[j].score >= rule.tau) indices.push_back(static_cast<std::uint32_t>(j));
    } else {
        throw std::invalid_argument("invalid selection mode");
    }
    return Channels(d, indices);
}

Channels detect_channels(MatrixView samples, Detection rule, MatrixView activations) {
    return select_channels(score_channels(samples, activations), rule);
}

void split_channels(const Channels& channels, std::span<const float> dense,
                    std::span<float> outliers, std::span<float> bulk) {
    const auto rows = check_spans(channels, dense, outliers, bulk);
    const auto gather = [&](auto indices, auto target) {
        for (std::size_t i = 0; i < rows; ++i)
            for (std::size_t j = 0; j < indices.size(); ++j)
                std::memcpy(&target[i * indices.size() + j],
                            &dense[i * channels.columns() + indices[j]], sizeof(float));
    };
    gather(channels.outlier_indices(), outliers);
    gather(channels.bulk_indices(), bulk);
}

void restore_channels(const Channels& channels, std::span<const float> outliers,
                      std::span<const float> bulk, std::span<float> dense) {
    const auto rows = check_spans(channels, dense, outliers, bulk);
    const auto scatter = [&](auto indices, auto source) {
        for (std::size_t i = 0; i < rows; ++i)
            for (std::size_t j = 0; j < indices.size(); ++j)
                std::memcpy(&dense[i * channels.columns() + indices[j]],
                            &source[i * indices.size() + j], sizeof(float));
    };
    scatter(channels.outlier_indices(), outliers);
    scatter(channels.bulk_indices(), bulk);
}

} // namespace ocs
