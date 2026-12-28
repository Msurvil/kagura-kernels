// SPDX-License-Identifier: MIT
#include "aps/predictor.hpp"
#include "detail.hpp"

#include <algorithm>

namespace aps {
namespace {

// Keep a small sorted prefix. Scanning IDs in order breaks equal scores by ID.
template<class Score>
std::size_t rank(std::span<const Score> scores, std::span<Expert> output) {
    if (output.empty()) return 0;
    std::size_t used = 0;
    for (Expert id = 0; id < scores.size(); ++id) {
        if (!scores[id]) continue;
        if (used == output.size() && scores[id] <= scores[output.back()]) continue;
        if (used < output.size()) ++used;
        std::size_t pos = used - 1;
        while (pos && scores[id] > scores[output[pos - 1]]) {
            output[pos] = output[pos - 1];
            --pos;
        }
        output[pos] = id;
    }
    return used;
}

Expert checked_fanout(Shape shape, Expert fanout) {
    if (!fanout) throw std::invalid_argument("fanout must be positive");
    return std::min(shape.num_experts, fanout);
}

} // namespace

MarkovTransitionPredictor::MarkovTransitionPredictor(Shape shape, Expert fanout)
    : Predictor(shape), fanout_(checked_fanout(shape, fanout)),
      samples_(detail::product<std::size_t>(shape.num_layers - 1, shape.num_experts)),
      table_(detail::product<std::size_t>(samples_.size(), fanout_)),
      previous_(shape.top_k), previous_layer_(shape.num_layers), scores_(shape.num_experts) {}

void MarkovTransitionPredictor::reset() noexcept {
    std::fill(samples_.begin(), samples_.end(), 0);
    std::fill(table_.begin(), table_.end(), Entry{});
    previous_layer_ = shape_.num_layers;
}

void MarkovTransitionPredictor::update(std::size_t row, Route targets) {
    auto entries = std::span(table_).subspan(row * fanout_, fanout_);
    auto& samples = samples_[row];
    if (samples == std::numeric_limits<std::uint16_t>::max()) {
        samples /= 2;
        for (auto& entry : entries) entry.count /= 2;
    }
    ++samples;

    // Misra-Gries heavy hitters. A full row charges a novel ID against
    // every incumbent, so new modes can displace stale entries.
    for (Expert id : targets) {
        Entry* match = nullptr;
        Entry* empty = nullptr;
        for (auto& entry : entries) {
            if (entry.count && entry.target == id) {
                match = &entry;
                break;
            }
            if (!entry.count) empty = &entry;
        }
        if (match) {
            ++match->count;
        } else if (empty) {
            *empty = {id, 1};
        } else {
            for (auto& entry : entries) --entry.count;
        }
    }
}

void MarkovTransitionPredictor::observe(Layer layer, Route actual) {
    shape_.validate_route(layer, actual);
    if (layer && previous_layer_ == layer - 1) {
        const auto base = static_cast<std::size_t>(previous_layer_) * shape_.num_experts;
        for (Expert id : previous_) update(base + id, actual);
    }
    std::copy(actual.begin(), actual.end(), previous_.begin());
    previous_layer_ = layer;
}

std::size_t MarkovTransitionPredictor::predict(Layer layer, Route current,
                                              std::span<Expert> output, Route) const {
    shape_.validate_route(layer, current);
    if (layer + 1 == shape_.num_layers || output.empty()) return 0;
    std::fill(scores_.begin(), scores_.end(), 0);
    const auto base = static_cast<std::size_t>(layer) * shape_.num_experts;
    for (Expert id : current) {
        const auto row = base + id;
        if (!samples_[row]) continue;
        const auto entries = std::span(table_).subspan(row * fanout_, fanout_);
        for (const auto& entry : entries) {
            // Sum conditional frequencies in fixed point, giving each source equal weight.
            scores_[entry.target] += (std::uint64_t{entry.count} << 16) / samples_[row];
        }
    }
    return rank<std::uint64_t>(scores_, output);
}

WindowMomentumPredictor::WindowMomentumPredictor(Shape shape)
    : Predictor(shape),
      heat_(detail::product<std::size_t>(shape.num_layers, shape.num_experts)) {}

void WindowMomentumPredictor::reset() noexcept {
    std::fill(heat_.begin(), heat_.end(), 0);
}

void WindowMomentumPredictor::observe(Layer layer, Route actual) {
    shape_.validate_route(layer, actual);
    auto scores = std::span(heat_).subspan(static_cast<std::size_t>(layer) * shape_.num_experts,
                                           shape_.num_experts);
    // Each visit retains 7/8 of the previous score. The limit is 8 * 2^24.
    for (auto& score : scores) score = (score * 7u) / 8u;
    for (Expert id : actual) scores[id] += 1u << 24;
}

std::size_t WindowMomentumPredictor::predict(Layer layer, Route current,
                                            std::span<Expert> output, Route) const {
    shape_.validate_route(layer, current);
    if (layer + 1 == shape_.num_layers) return 0;
    const auto base = static_cast<std::size_t>(layer + 1) * shape_.num_experts;
    return rank<std::uint32_t>(std::span(heat_).subspan(base, shape_.num_experts), output);
}

std::size_t OracleLookaheadPredictor::predict(Layer layer, Route current,
                                             std::span<Expert> output, Route lookahead) const {
    shape_.validate_route(layer, current);
    if (layer + 1 == shape_.num_layers) return 0;
    shape_.validate_route(layer + 1, lookahead);
    const auto n = std::min(output.size(), lookahead.size());
    std::copy_n(lookahead.begin(), n, output.begin());
    return n;
}

} // namespace aps
