#include "draft_reject/sampler.hpp"
#include "detail.hpp"

#include <algorithm>
#include <limits>
#include <numeric>

namespace draft_reject {
namespace {

struct Sum {
    double total = 0.0;
    double error = 0.0;

    void add(double value) noexcept {
        const double adjusted = value - error;
        const double next = total + adjusted;
        error = (next - total) - adjusted;
        total = next;
    }
};

} // namespace

Distribution::Distribution(std::size_t vocabulary)
    : probabilities_(detail::checked_size(vocabulary)) {
    std::fill(probabilities_.begin(), probabilities_.end(), 1.0 / static_cast<double>(vocabulary));
}

Distribution::Distribution(std::span<const double> weights)
    : probabilities_(detail::checked_size(weights.size())) {
    assign_weights(weights);
}

void Distribution::assign_weights(std::span<const double> weights) {
    if (weights.empty() || weights.size() != size()) {
        throw std::invalid_argument("weight vocabulary mismatch");
    }
    Token best = 0;
    for (Token i = 0; i < weights.size(); ++i) {
        if (!std::isfinite(weights[i]) || weights[i] < 0.0) {
            throw std::invalid_argument("weights must be finite and nonnegative");
        }
        if (weights[i] > weights[best]) {
            best = i;
        }
    }
    const double peak = weights[best];
    if (peak == 0.0) {
        throw std::invalid_argument("weights must have positive total mass");
    }
    // Keep normalized inputs intact and scale extreme weights before summing.
    const double scale = peak > 1.0 || peak < std::numeric_limits<double>::min() ? peak : 1.0;
    Sum sum;
    for (std::size_t i = 0; i < size(); ++i) {
        probabilities_[i] = weights[i] / scale;
        sum.add(probabilities_[i]);
    }
    for (double& p : probabilities_) {
        p /= sum.total;
    }
    mode_ = best;
}

void Sampler::filter(std::span<const double> logits, Distribution& output, Filter options) {
    const std::size_t n = order_.size();
    if (n == 0 || logits.size() != n || output.size() != n) {
        throw std::invalid_argument("logit or output vocabulary mismatch");
    }
    if (!(options.temperature >= 0.0) || !(options.top_p >= 0.0 && options.top_p <= 1.0)) {
        throw std::invalid_argument("expected nonnegative temperature and top_p in [0, 1]");
    }

    Token best = 0;
    for (Token i = 0; i < n; ++i) {
        if (std::isnan(logits[i]) || logits[i] == std::numeric_limits<double>::infinity()) {
            throw std::invalid_argument("logits must be finite or negative infinity");
        }
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    const double peak = logits[best];
    if (!std::isfinite(peak)) {
        throw std::invalid_argument("all tokens are masked");
    }
    output.mode_ = best;
    auto& p = output.probabilities_;
    if (options.temperature == 0.0 || options.top_k == 1 || options.top_p == 0.0) {
        std::fill(p.begin(), p.end(), 0.0);
        p[best] = 1.0;
        return;
    }

    const std::size_t k = options.top_k == 0 ? n : std::min(n, options.top_k);
    const bool rank = k < n || options.top_p < 1.0;
    if (rank) {
        std::iota(order_.begin(), order_.end(), Token{0});
        const auto higher = [logits](Token a, Token b) {
            return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
        };
        if (k < n) {
            std::partial_sort(order_.begin(), order_.begin() + k, order_.end(), higher);
        } else {
            std::sort(order_.begin(), order_.end(), higher);
        }
    }

    // Read before writing each element so logits may alias the output row.
    const double t = options.temperature;
    Sum sum;
    for (std::size_t position = 0; position < k; ++position) {
        const std::size_t i = rank ? order_[position] : position;
        const double x = logits[i];
        if (!std::isfinite(x)) {
            p[i] = 0.0;
        } else {
            const double delta = x - peak;
            // Opposite-sign finite logits can overflow during subtraction.
            p[i] = std::exp(std::isfinite(delta) ? delta / t : x / t - peak / t);
        }
        sum.add(p[i]);
    }
    std::size_t keep = k;
    if (options.top_p < 1.0) {
        const double cutoff = options.top_p * sum.total;
        Sum prefix;
        keep = 0;
        do {
            prefix.add(p[order_[keep++]]);
        } while (keep < k && prefix.total < cutoff);
        sum = prefix;
    }
    for (std::size_t i = keep; i < n; ++i) {
        p[order_[i]] = 0.0;
    }
    for (std::size_t i = 0; i < keep; ++i) {
        p[rank ? order_[i] : i] /= sum.total;
    }
}

} // namespace draft_reject
