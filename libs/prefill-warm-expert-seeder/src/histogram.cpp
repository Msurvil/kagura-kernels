#include "warm_seeder/histogram.hpp"

#include "detail.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace warm_seeder {

Weighting Weighting::uniform() noexcept {
    return Weighting(Mode::uniform);
}

Weighting Weighting::exponential(double half_life) {
    if (!std::isfinite(half_life) || half_life <= 0) {
        throw std::invalid_argument("half-life must be finite and positive");
    }
    Weighting result(Mode::exponential);
    result.half_life_ = half_life;
    return result;
}

Weighting Weighting::linear_tail(std::size_t tail_tokens, float peak) {
    if (tail_tokens == 0 || !std::isfinite(peak) || peak < 1) {
        throw std::invalid_argument("a tail ramp requires a width and a finite peak >= 1");
    }
    Weighting result(Mode::linear_tail);
    result.tail_ = tail_tokens;
    result.tail_weight_ = peak;
    return result;
}

Weighting Weighting::dual_window(std::size_t prefix_tokens, float prefix_weight,
                                 std::size_t tail_tokens, float tail_weight) {
    if ((prefix_tokens == 0 && tail_tokens == 0) ||
        !std::isfinite(prefix_weight) || prefix_weight < 0 ||
        !std::isfinite(tail_weight) || tail_weight < 0) {
        throw std::invalid_argument("invalid window lengths or weights");
    }
    Weighting result(Mode::dual_window);
    result.prefix_ = prefix_tokens;
    result.tail_ = tail_tokens;
    result.prefix_weight_ = prefix_weight;
    result.tail_weight_ = tail_weight;
    return result;
}

double Weighting::weight(std::size_t pos, std::size_t tokens) const noexcept {
    const auto age = tokens - 1 - pos;
    switch (mode_) {
    case Mode::uniform:
        return 1;
    case Mode::exponential:
        return std::exp2(-static_cast<double>(age) / half_life_);
    case Mode::linear_tail: {
        const auto width = std::min(tail_, tokens);
        if (age >= width) {
            return 1;
        }
        const double fraction = static_cast<double>(width - age) / static_cast<double>(width);
        return 1 + (tail_weight_ - 1) * fraction;
    }
    case Mode::dual_window:
        return (pos < prefix_ ? prefix_weight_ : 0) + (age < tail_ ? tail_weight_ : 0);
    }
    return 0;
}

Histogram::Histogram(std::size_t layers, std::size_t experts, std::size_t tokens,
                     Weighting weighting)
    : layers_(layers), experts_(experts), utility_(detail::cells(layers, experts)),
      frequency_(utility_.size()), seen_(experts) {
    weights_.resize(tokens);
    for (std::size_t pos = 0; pos < tokens; ++pos) {
        weights_[pos] = weighting.weight(pos, tokens);
    }
}

bool Histogram::add(std::size_t layer, Route route) noexcept {
    const auto ids = route.expert_ids;
    const auto gates = route.gate_weights;
    if (layer >= layers_ || route.token_pos >= tokens() || ids.empty() ||
        ids.size() != gates.size() || ids.size() > experts_ ||
        !detail::unique_ids(ids, seen_)) {
        return false;
    }
    const auto offset = layer * experts_;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (!std::isfinite(gates[i]) || gates[i] < 0 ||
            frequency_[offset + ids[i]] == std::numeric_limits<std::uint64_t>::max()) {
            return false;
        }
    }
    const double weight = weights_[route.token_pos];
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto index = offset + ids[i];
        utility_[index] += weight * gates[i];
        ++frequency_[index];
    }
    return true;
}

void Histogram::clear() noexcept {
    std::fill(utility_.begin(), utility_.end(), 0.0);
    std::fill(frequency_.begin(), frequency_.end(), std::uint64_t{0});
}

std::span<const double> Histogram::utility(std::size_t layer) const {
    if (layer >= layers_) {
        throw std::out_of_range("invalid utility layer");
    }
    return std::span<const double>(utility_).subspan(layer * experts_, experts_);
}

std::span<const std::uint64_t> Histogram::frequency(std::size_t layer) const {
    if (layer >= layers_) {
        throw std::out_of_range("invalid frequency layer");
    }
    return std::span<const std::uint64_t>(frequency_).subspan(layer * experts_, experts_);
}

} // namespace warm_seeder
