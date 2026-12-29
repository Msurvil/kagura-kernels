#include "entropy_probe/analysis.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>

namespace entropy_probe {
namespace {

bool in_unit_interval(double value) {
    return value >= 0.0 && value <= 1.0;
}

double difference(Count left, Count right) {
    return left >= right ? static_cast<double>(left - right)
                         : -static_cast<double>(right - left);
}

// Sum p*log(p/q) - (p-q) so each term is nonnegative. The linear
// corrections sum to zero and allow accurate KL even for tiny shifts.
double kl_term(double p, double q, double delta) {
    if (p == 0.0) {
        return q;
    }
    if (q == 0.0) {
        return std::numeric_limits<double>::infinity();
    }
    const double x = delta / q;
    if (std::abs(x) < 1e-4) {
        // (1+x)*log(1+x)-x through x^5. The next term is x^6/30.
        return delta * x * (0.5 + x * (-1.0 / 6 + x * (1.0 / 12 - x / 20)));
    }
    return p * (std::abs(x) < 0.5 ? std::log1p(x) : std::log(p / q)) - delta;
}

// OLS with an intercept on the occupied ranks. Subtracting log(min count)
// from every response preserves the slope and keeps nearly tied bins distinct.
std::optional<ZipfFit> fit_zipf(std::span<const Count> ranked) {
    if (ranked.size() < 2) {
        return std::nullopt;
    }
    const Count base = ranked.back();
    if (base == ranked.front()) {
        return ZipfFit{0.0, std::nullopt};
    }

    double mean_x = 0.0, mean_y = 0.0;
    double xx = 0.0, yy = 0.0, xy = 0.0;
    for (std::size_t i = 0; i < ranked.size(); ++i) {
        const double rank = static_cast<double>(i + 1);
        const double x = std::log(rank);
        const double y = std::log1p(static_cast<double>(ranked[i] - base) /
                                    static_cast<double>(base));
        const double dx = x - mean_x;
        const double dy = y - mean_y;
        mean_x += dx / rank;
        mean_y += dy / rank;
        xx += dx * (x - mean_x);
        yy += dy * (y - mean_y);
        xy += dx * (y - mean_y);
    }
    return ZipfFit{-xy / xx, std::clamp(xy * xy / (xx * yy), 0.0, 1.0)};
}

} // namespace

Analyzer::Analyzer(std::size_t experts, Thresholds thresholds) : thresholds_(thresholds) {
    if (experts == 0 || !in_unit_interval(thresholds.dead_epsilon) ||
        !in_unit_interval(thresholds.collapse_threshold)) {
        throw std::invalid_argument("expected positive expert count and thresholds in [0, 1]");
    }
    ranked_.resize(experts);
    // Store the full buffer so copies also have room for all expert IDs.
    dead_ids_.resize(experts);
}

std::optional<LayerStats> Analyzer::analyze(const Probe& probe, std::size_t layer, Phase phase) {
    if (ranked_.size() != probe.experts()) {
        throw std::invalid_argument("analyzer and probe expert counts differ");
    }
    const Count total = probe.total(layer, phase);
    dead_count_ = 0;
    if (total == 0) {
        return std::nullopt;
    }

    const auto bins = probe.counts(layer, phase);
    const double n = static_cast<double>(total);
    const double e = static_cast<double>(bins.size());
    LayerStats stats{};
    stats.total = total;
    std::size_t occupied = 0;
    for (std::size_t i = 0; i < bins.size(); ++i) {
        const Count count = bins[i];
        ranked_[i] = count;
        const double p = static_cast<double>(count) / n;
        // A share just below one can round to one for large totals.
        if (thresholds_.dead_epsilon == 1.0 ? count < total : p < thresholds_.dead_epsilon) {
            dead_ids_[dead_count_++] = i;
        }
        if (count > 0) {
            ++occupied;
            // Evaluate -log(p) using the exact remaining count near p = 1.
            stats.entropy += p * std::log1p(static_cast<double>(total - count) /
                                           static_cast<double>(count));
        }
    }
    stats.dead_count = dead_count_;
    std::sort(ranked_.begin(), ranked_.end(), std::greater<Count>{});
    stats.top1_share = static_cast<double>(ranked_.front()) / n;
    stats.collapsed = stats.top1_share > thresholds_.collapse_threshold;
    stats.zipf = fit_zipf(std::span<const Count>(ranked_).first(occupied));

    const std::size_t top_k = 1 + (bins.size() - 1) / 10;
    Count top_mass = 0;
    for (std::size_t i = 0; i < top_k; ++i) {
        top_mass += ranked_[i];
    }
    stats.top10pct_share = static_cast<double>(top_mass) / n;

    const double max_entropy = std::log(e);
    if (ranked_.front() == ranked_.back()) {
        // This also defines the one-expert normalization without dividing by zero.
        stats.entropy = max_entropy;
        stats.normalized_entropy = 1.0;
        stats.effective_experts = e;
        stats.normalized_perplexity = 1.0;
        return stats;
    }
    if (occupied == 1) {
        stats.effective_experts = 1.0;
        stats.normalized_perplexity = 1.0 / e;
        stats.gini = (e - 1.0) / e;
        stats.cv = std::sqrt(e - 1.0);
        return stats;
    }
    stats.entropy = std::min(stats.entropy, max_entropy);
    stats.normalized_entropy = stats.entropy / max_entropy;
    stats.effective_experts = std::min(e, std::exp(stats.entropy));
    stats.normalized_perplexity = stats.effective_experts / e;

    // Work relative to the integer part of the mean, retaining one-count
    // differences even for counts above the exact integer range of double.
    const Count center = total / bins.size();
    const double fraction = static_cast<double>(total % bins.size()) / e;
    double squares = 0.0, gaps = 0.0;
    for (std::size_t i = 0; i < ranked_.size(); ++i) {
        const Count count = ranked_[i];
        const double deviation = difference(count, center) - fraction;
        squares += deviation * deviation;
        if (i > 0) {
            // Each adjacent gap separates i * (E - i) unordered pairs.
            gaps += static_cast<double>(ranked_[i - 1] - count) *
                    static_cast<double>(i) * static_cast<double>(ranked_.size() - i);
        }
    }
    stats.cv = std::sqrt(squares / e) / (n / e);
    stats.gini = gaps / (e * n);
    return stats;
}

std::optional<Shift> compare(const Probe& before, const Probe& after,
                             std::size_t layer, Phase phase) {
    if (before.layers() != after.layers() || before.experts() != after.experts()) {
        throw std::invalid_argument("trace dimensions differ");
    }
    const Count left_total = before.total(layer, phase);
    const Count right_total = after.total(layer, phase);
    if (left_total == 0 || right_total == 0) {
        return std::nullopt;
    }
    const auto left = before.counts(layer, phase);
    const auto right = after.counts(layer, phase);
    const double n = static_cast<double>(left_total);
    const double m = static_cast<double>(right_total);
    Shift shift{};
    for (std::size_t i = 0; i < left.size(); ++i) {
        const double p = static_cast<double>(left[i]) / n;
        const double q = static_cast<double>(right[i]) / m;
        double delta = p - q;
        if (left_total == right_total) {
            delta = difference(left[i], right[i]) / n;
        } else if (p > 0.5 && q > 0.5) {
            // Compare residual masses when both shares are close to one.
            delta = static_cast<double>(right_total - right[i]) / m -
                    static_cast<double>(left_total - left[i]) / n;
        }
        shift.total_variation += std::abs(delta);
        shift.kl_divergence += kl_term(p, q, delta);
    }
    shift.total_variation = std::min(1.0, 0.5 * shift.total_variation);
    return shift;
}

} // namespace entropy_probe
