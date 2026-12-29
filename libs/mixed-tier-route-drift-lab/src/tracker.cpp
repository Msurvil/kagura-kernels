#include "route_drift/tracker.hpp"
#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace route_drift {
namespace {

void record(FlipCount& count, bool flipped) noexcept {
    ++count.samples;
    count.flips += flipped;
}

void add(Metrics& sum, const Metrics& value) noexcept {
    sum.jaccard += value.jaccard;
    sum.recall += value.recall;
    sum.top1 += value.top1;
    sum.weighted_jaccard += value.weighted_jaccard;
    sum.rbo += value.rbo;
    sum.gate_l1 += value.gate_l1;
    sum.cosine_distance += value.cosine_distance;
}

void average(Metrics& sum, double n) noexcept {
    sum.jaccard /= n;
    sum.recall /= n;
    sum.top1 /= n;
    sum.weighted_jaccard /= n;
    sum.rbo /= n;
    sum.gate_l1 /= n;
    sum.cosine_distance /= n;
}

} // namespace

std::optional<double> FlipCount::probability() const noexcept {
    if (samples == 0) {
        return std::nullopt;
    }
    return static_cast<double>(flips) / static_cast<double>(samples);
}

void MarginStats::observe(double margin, bool flipped) noexcept {
    // Keep centered moments in units of the largest observed margin. This also
    // handles imported margins whose squares would overflow a double.
    if (margin > scale_) {
        const double ratio = scale_ / margin;
        mean_ *= ratio;
        m2_ *= ratio * ratio;
        covariance_ *= ratio;
        scale_ = margin;
    }
    record(total_, flipped);
    const auto it = std::upper_bound(margin_edges.begin(), margin_edges.end(), margin);
    record(bins_[static_cast<std::size_t>(it - margin_edges.begin())], flipped);

    const double x = scale_ > 0.0 ? margin / scale_ : 0.0;
    const double delta = x - mean_;
    mean_ += delta / static_cast<double>(total_.samples);
    m2_ += delta * (x - mean_);
    covariance_ += delta * (static_cast<double>(flipped) - *total_.probability());
}

std::optional<double> MarginStats::correlation() const noexcept {
    if (m2_ <= 0.0 || total_.flips == 0 || total_.flips == total_.samples) {
        return std::nullopt;
    }
    const double binary_m2 = *total_.probability() * static_cast<double>(total_.samples - total_.flips);
    return std::clamp(covariance_ / (std::sqrt(m2_) * std::sqrt(binary_m2)), -1.0, 1.0);
}

std::optional<double> LayerSummary::cascade_gap() const noexcept {
    const auto changed = after_flip.probability();
    const auto stable = after_stable.probability();
    if (!changed || !stable) {
        return std::nullopt;
    }
    return *changed - *stable;
}

DriftTracker::DriftTracker(std::size_t tokens, TrackerOptions options) : options_(options) {
    detail::validate_persistence(options.persistence);
    if (tokens == 0 || !(options.spike_threshold >= 0.0 && options.spike_threshold <= 1.0)) {
        throw std::invalid_argument("expected positive token count and spike threshold in [0,1]");
    }
    options_.backend = resolve_backend(options.backend);
    histories_.resize(tokens);
}

void DriftTracker::reset() noexcept {
    used_ = 0;
    k_ = 0;
    margins_ = {};
    std::fill(histories_.begin(), histories_.end(), TokenHistory{});
}

const LayerSummary& DriftTracker::push_layer(std::span<const Route> baseline,
                                             std::span<const Route> quantized,
                                             std::span<Metrics> per_token) {
    if (used_ == layer_count) {
        throw std::out_of_range("all 40 layers are already recorded");
    }
    const auto tokens = histories_.size();
    if (tokens == 0 || baseline.size() != tokens || quantized.size() != tokens
        || (!per_token.empty() && per_token.size() != tokens)) {
        throw std::invalid_argument("layer sizes must match the tracker token count");
    }
    // Validate the entire layer before updating any history or output.
    const auto expected_k = used_ == 0 ? baseline.front().size() : k_;
    for (std::size_t i = 0; i < tokens; ++i) {
        detail::validate_pair(baseline[i], quantized[i]);
        if (baseline[i].size() != expected_k) {
            throw std::invalid_argument("K must be constant within and across layers");
        }
    }
    const auto match = detail::matcher(options_.backend);
    k_ = expected_k;
    auto& summary = layers_[used_];
    summary = {};
    summary.layer = used_;
    std::size_t ever_flipped = 0;
    for (std::size_t i = 0; i < tokens; ++i) {
        const auto value = detail::evaluate(baseline[i], quantized[i], options_.persistence, match);
        if (!per_token.empty()) {
            per_token[i] = value;
        }
        add(summary.mean, value);
        const bool flipped = value.jaccard < 1.0;
        summary.margins.observe(baseline[i].margin(), flipped);
        margins_.observe(baseline[i].margin(), flipped);

        auto& token = histories_[i];
        if (used_ != 0) {
            record(token.previous_flip ? summary.after_flip : summary.after_stable, flipped);
        }
        token.previous_flip = flipped;
        token.flips += flipped;
        token.cumulative_divergence += 1.0 - value.jaccard;
        ever_flipped += token.flips > 0;
    }

    const double n = static_cast<double>(tokens);
    average(summary.mean, n);
    summary.ever_flip_rate = static_cast<double>(ever_flipped) / n;
    summary.divergence = 1.0 - summary.mean.jaccard;
    summary.cumulative_divergence = summary.divergence;
    if (used_ != 0) {
        const auto& previous = layers_[used_ - 1];
        summary.cumulative_divergence += previous.cumulative_divergence;
        summary.delta = summary.divergence - previous.divergence;
        summary.spike = summary.delta > 0.0 && summary.delta >= options_.spike_threshold;
    }
    if (layers_[0].divergence > 0.0) {
        summary.amplification = summary.divergence / layers_[0].divergence;
    }
    ++used_;
    return summary;
}

} // namespace route_drift
