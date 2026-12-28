// SPDX-License-Identifier: MIT
#include "sampler_warp/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace sampler_warp {
namespace {

constexpr double infinity = std::numeric_limits<double>::infinity();

std::size_t checked_size(std::size_t n) {
    if (n > invalid_token) {
        throw std::length_error("Vocabulary exceeds the token ID range");
    }
    return n;
}

bool higher(const Candidate& a, const Candidate& b) noexcept {
    return a.logit > b.logit || (a.logit == b.logit && a.token_id < b.token_id);
}

bool enabled(const Penalties& p) noexcept {
    return p.window && (p.repetition_penalty != 1.0 || p.frequency_penalty != 0.0 ||
                        p.presence_penalty != 0.0);
}

bool enabled(const DryPenalty& p) noexcept {
    return p.window > p.allowed_length && p.multiplier > 0.0 && p.base > 0.0;
}

// A very long repeated suffix can overflow pow. Keep finite inputs in the
// support even if all candidates incur an overflowing penalty.
double bounded(double value) noexcept {
    constexpr double limit = std::numeric_limits<double>::max();
    return std::clamp(value, -limit, limit);
}

// The usual unmasked, unfiltered input lets us touch only the history IDs.
// After masking or reordering, fall back to a scan of the remaining candidates.
template<class Adjust>
void apply_counts(std::span<Candidate> items, std::span<std::size_t> counts,
                  std::span<const TokenId> history, Adjust adjust) noexcept {
    const auto direct = [items](TokenId id) {
        return id < items.size() && items[id].token_id == id;
    };
    const auto apply = [&](Candidate& c) {
        auto& count = counts[c.token_id];
        if (count && c.logit != infinity) {
            c.logit = bounded(adjust(c.logit, count));
        }
        count = 0;
    };
    if (std::all_of(history.begin(), history.end(), direct)) {
        for (auto id : history) {
            apply(items[id]);
        }
    } else {
        for (auto& c : items) {
            apply(c);
        }
        // Counts for filtered or masked IDs may still be nonzero.
        for (auto id : history) {
            if (id < counts.size()) {
                counts[id] = 0;
            }
        }
    }
}

} // namespace

SamplerWorkspace::SamplerWorkspace(std::size_t vocab_size)
    : items_(checked_size(vocab_size)), weights_(vocab_size), counts_(vocab_size),
      matches_(vocab_size) {}

bool SamplerWorkspace::reset(std::span<const float> logits) noexcept {
    size_ = 0;
    mass_ = 0.0;
    ranked_ = false;
    if (logits.size() > items_.size()) {
        return false;
    }
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (logits[i] > -infinity) { // also rejects NaNs
            items_[size_++] = {static_cast<TokenId>(i), logits[i]};
        }
    }
    return size_ != 0;
}

void SamplerWorkspace::penalties(std::span<const TokenId> history, const Penalties& p) noexcept {
    if (!size_ || history.empty() || !enabled(p)) {
        return;
    }
    history = history.last(std::min(p.window, history.size()));
    for (auto id : history) {
        if (id < counts_.size()) {
            ++counts_[id];
        }
    }
    const double repetition = p.repetition_penalty > 0.0 ? p.repetition_penalty : 1.0;
    apply_counts({items_.data(), size_}, counts_, history, [&](double x, std::size_t n) {
        x = bounded(x < 0.0 ? x * repetition : x / repetition);
        return x - static_cast<double>(n) * p.frequency_penalty - p.presence_penalty;
    });
    mass_ = 0.0;
    ranked_ = false;
}

void SamplerWorkspace::dry(std::span<const TokenId> history, const DryPenalty& p) noexcept {
    history = history.last(std::min(p.window, history.size()));
    const auto n = history.size();
    if (!size_ || !enabled(p) || n <= p.allowed_length) {
        return;
    }

    // Z algorithm on the reversed window. The prefix at offset d matches a
    // suffix immediately preceding history[n-d]. Reuse matches inside [l,r).
    // For histories longer than scratch, extend uncached matches directly.
    std::size_t l = 0, r = 0;
    for (std::size_t d = 1; d <= n - p.allowed_length; ++d) {
        std::size_t len = 0;
        if (d < r && d - l <= matches_.size()) {
            len = std::min(r - d, matches_[d - l - 1]);
        }
        while (len < n - d && history[n - 1 - len] == history[n - 1 - d - len]) {
            ++len;
        }
        if (d <= matches_.size()) {
            matches_[d - 1] = len;
        }
        if (d + len > r) {
            l = d;
            r = d + len;
        }
        const auto next = history[n - d];
        if (next < counts_.size() && len >= p.allowed_length) {
            counts_[next] = std::max(counts_[next], len - p.allowed_length + 1);
        }
    }
    apply_counts({items_.data(), size_}, counts_, history, [&](double x, std::size_t match) {
        return x - p.multiplier * std::pow(p.base, static_cast<double>(match - 1));
    });
    mass_ = 0.0;
    ranked_ = false;
}

const Candidate& SamplerWorkspace::best() const noexcept {
    const auto* first = items_.data();
    return ranked_ ? *first : *std::min_element(first, first + size_, higher);
}

void SamplerWorkspace::temperature(double value) noexcept {
    if (!size_ || value == 1.0 || !std::isfinite(value)) {
        return;
    }
    if (value <= 0.0) {
        items_[0] = best();
        size_ = 1;
        ranked_ = true;
    } else {
        // At tiny temperatures, distinct finite floats could both scale to
        // infinity. Center first in that range so the maximum stays distinct.
        if (value < std::numeric_limits<float>::max() / std::numeric_limits<double>::max()) {
            const double peak = best().logit;
            if (peak != infinity) {
                for (std::size_t i = 0; i < size_; ++i) {
                    items_[i].logit = bounded(items_[i].logit - peak);
                }
            }
        }
        for (std::size_t i = 0; i < size_; ++i) {
            auto& x = items_[i].logit;
            if (x != infinity) {
                x = bounded(x / value);
            }
        }
        ranked_ = false;
    }
    mass_ = 0.0;
}

void SamplerWorkspace::rank() noexcept {
    if (!ranked_ && size_ > 1) {
        std::sort(items_.data(), items_.data() + size_, higher);
        ranked_ = true;
        mass_ = 0.0;
    }
}

void SamplerWorkspace::top_k(std::size_t k) noexcept {
    if (k == 0 || k >= size_) {
        return;
    }
    if (k == 1) {
        items_[0] = best();
    } else if (!ranked_) {
        auto* first = items_.data();
        std::size_t count = size_;
        if (size_ / k >= 4) {
            // Partition in batches of 2k. The first discarded element is a
            // strict bound on subsequent candidates that can enter the top k.
            const auto partition = [first, k] {
                std::nth_element(first, first + k, first + 2 * k, higher);
                return first[k];
            };
            auto bound = partition();
            count = k;
            for (std::size_t i = 2 * k; i < size_; ++i) {
                if (higher(first[i], bound)) {
                    first[count++] = first[i];
                    if (count == 2 * k) {
                        bound = partition();
                        count = k;
                    }
                }
            }
        }
        if (count > k) {
            std::nth_element(first, first + k, first + count, higher);
        }
    }
    size_ = k;
    mass_ = 0.0;
    rank(); // canonicalize the implementation-dependent partition order
}

void SamplerWorkspace::softmax() noexcept {
    if (mass_ > 0.0) {
        return;
    }
    const double peak = best().logit;
    for (const auto& [id, x] : candidates()) {
        // Equal +infinities split the mass, avoiding inf - inf.
        const double w = x == peak ? 1.0 : std::exp(x - peak);
        weights_[id] = w;
        mass_ += w;
    }
}

void SamplerWorkspace::retain_mass(double fraction) noexcept {
    const double target = fraction * mass_;
    double prefix = 0.0;
    std::size_t keep = 0;
    do {
        prefix += weights_[items_[keep++].token_id];
    } while (keep < size_ && prefix < target);
    size_ = keep;
    mass_ = prefix;
}

void SamplerWorkspace::top_p(double p) noexcept {
    if (size_ > 1 && p < 1.0) {
        rank();
        softmax();
        retain_mass(p);
    }
}

void SamplerWorkspace::min_p(double p) noexcept {
    if (size_ < 2 || !(p > 0.0)) {
        return;
    }
    auto* first = items_.data();
    const double peak = best().logit;
    const double cutoff = std::log(std::min(p, 1.0));
    const auto* end = std::remove_if(first, first + size_, [peak, cutoff](const Candidate& c) {
        return c.logit != peak && c.logit - peak < cutoff;
    });
    const auto keep = static_cast<std::size_t>(end - first);
    if (size_ != keep) {
        size_ = keep;
        mass_ = 0.0;
    }
}

void SamplerWorkspace::typical_p(double p) noexcept {
    if (size_ < 2 || !(p < 1.0)) {
        return;
    }
    softmax();
    // |surprisal - entropy| = |shifted logit - mean shifted logit|.
    // The normalization constant cancels, even after earlier truncation.
    auto* first = items_.data();
    const double peak = best().logit;
    const auto shifted = [peak](const Candidate& c) {
        return c.logit == peak ? 0.0 : c.logit - peak;
    };
    double mean = 0.0;
    for (const auto& c : candidates()) {
        if (weights_[c.token_id] > 0.0) {
            mean += weights_[c.token_id] * shifted(c);
        }
    }
    mean /= mass_;
    std::sort(first, first + size_, [mean, shifted](const Candidate& a, const Candidate& b) {
        const double da = std::abs(shifted(a) - mean);
        const double db = std::abs(shifted(b) - mean);
        return da < db || (da == db && a.token_id < b.token_id);
    });
    ranked_ = false;
    retain_mass(p);
}

void SamplerWorkspace::xtc(double probability, double threshold, Philox& rng) noexcept {
    if (size_ < 2 || !(probability > 0.0) ||
        (probability < 1.0 && rng.uniform_double() >= probability)) {
        return;
    }
    rank();
    softmax();
    const double cutoff = std::clamp(threshold, 0.0, 1.0) * mass_;
    std::size_t eligible = 0;
    while (eligible < size_ && weights_[items_[eligible].token_id] >= cutoff) {
        ++eligible;
    }
    if (eligible > 1) {
        // Keep the least likely eligible choice and the entire tail.
        auto* first = items_.data();
        std::move(first + eligible - 1, first + size_, first);
        size_ -= eligible - 1;
        mass_ = 0.0;
    }
}

Sample SamplerWorkspace::draw(Philox& rng) noexcept {
    if (!size_) {
        return {};
    }
    if (size_ == 1) {
        return {items_[0].token_id, 1.0, 0.0};
    }
    softmax();
    const double target = rng.uniform_double() * mass_;
    double prefix = 0.0;
    TokenId selected = items_[0].token_id;
    for (const auto& c : candidates()) {
        const double w = weights_[c.token_id];
        if (w > 0.0) {
            selected = c.token_id; // last positive weight also covers a rounded-up target
            prefix += w;
            if (prefix > target) {
                break;
            }
        }
    }
    const double probability = weights_[selected] / mass_;
    return {selected, probability, std::log(probability)};
}

Sample SamplerWorkspace::sample(std::span<const float> logits, std::span<const TokenId> history,
                                const SamplingParams& params, Philox& rng) noexcept {
    if (params.temperature == 0.0 &&
        (history.empty() || (!enabled(params.penalties) && !enabled(params.dry)))) {
        // Avoid writing a full candidate array on the common greedy path.
        Candidate best{invalid_token, -infinity};
        if (logits.size() <= items_.size()) {
            for (std::size_t i = 0; i < logits.size(); ++i) {
                if (logits[i] > best.logit) {
                    best = {static_cast<TokenId>(i), logits[i]};
                }
            }
        }
        size_ = best.token_id == invalid_token ? 0 : 1;
        mass_ = 0.0;
        ranked_ = true;
        if (size_) {
            items_[0] = best;
        }
        return draw(rng);
    }
    if (!reset(logits)) {
        return {};
    }
    penalties(history, params.penalties);
    dry(history, params.dry);
    temperature(params.temperature);
    top_k(params.top_k);
    top_p(params.top_p);
    min_p(params.min_p);
    typical_p(params.typical_p);
    xtc(params.xtc_probability, params.xtc_threshold, rng);
    return draw(rng);
}

} // namespace sampler_warp
