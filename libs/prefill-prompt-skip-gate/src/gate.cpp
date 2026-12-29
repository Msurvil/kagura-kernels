#include "prompt_skip/gate.hpp"

#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace prompt_skip {
namespace {

Config validate(Config config) {
    if (!config.num_layers || config.skip_start_layer > config.num_layers) {
        throw std::invalid_argument("invalid layer range");
    }
    if (!(config.keep_ratio >= 0.0 && config.keep_ratio <= 1.0)) {
        throw std::invalid_argument("keep_ratio must be in [0, 1]");
    }
    detail::validate_weights(config.weights);
    // Even an empty requested window must retain the next-token query.
    config.tail_w = std::max(config.tail_w, std::size_t{1});
    return config;
}

Reason classify(const Config& config, std::size_t length, std::size_t layer, std::size_t middle) {
    if (config.require_exact_logits) {
        return Reason::exact_logits;
    }
    if (layer < config.skip_start_layer) {
        return Reason::early_layer;
    }
    if (length < config.min_skip_len) {
        return Reason::short_prompt;
    }
    if (!middle) {
        return Reason::protected_only;
    }
    return Reason::routed;
}

} // namespace

Gate::Gate(Config config, std::size_t max_length, Backend backend)
    : config_(validate(config)), backend_(detail::resolve_backend(backend)),
      scores_(max_length), indices_(max_length), mask_(max_length) {}

Decision Gate::route(std::size_t length, std::size_t layer, const Features& features) {
    if (length > mask_.size() || layer >= config_.num_layers) {
        throw std::out_of_range("prompt length or layer out of range");
    }
    const auto sinks = std::min(length, config_.sink_k);
    const auto tail = std::min(length, config_.tail_w);
    const auto middle = length - tail > sinks ? length - tail - sinks : 0;
    Diagnostics info{classify(config_, length, layer, middle), sinks, tail, middle, middle, 1.0};
    if (info.reason == Reason::routed) {
        info.kept_middle = static_cast<std::size_t>(
            std::ceil(config_.keep_ratio * static_cast<double>(middle)));
        if (info.kept_middle >= middle) {
            info.kept_middle = middle;
            info.reason = Reason::keep_all;
        }
    }

    auto mask = std::span(mask_).first(length);
    auto indices = std::span(indices_).first(length);
    std::fill(mask.begin(), mask.end(), std::uint8_t{1});
    if (info.reason != Reason::routed) {
        std::iota(indices.begin(), indices.end(), std::size_t{0});
        return {mask, indices, info};
    }

    const auto interior = mask.subspan(sinks, middle);
    std::fill(interior.begin(), interior.end(), std::uint8_t{0});
    if (info.kept_middle == 0) {
        info.retained_salience = 0.0;
    } else {
        auto scores = std::span(scores_).first(middle);
        detail::score_range(features, config_.weights, length, sinks, scores, backend_);

        // Use the output buffer as temporary space for local middle indices.
        auto candidates = indices.first(middle);
        std::iota(candidates.begin(), candidates.end(), std::size_t{0});
        const auto higher = [scores](std::size_t a, std::size_t b) {
            return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
        };
        std::nth_element(candidates.begin(), candidates.begin() + info.kept_middle,
                         candidates.end(), higher);
        for (auto i : candidates.first(info.kept_middle)) {
            interior[i] = 1;
        }
        double retained = 0.0;
        double total = 0.0;
        for (std::size_t i = 0; i < middle; ++i) {
            total += scores[i];
            retained += scores[i] * interior[i];
        }
        info.retained_salience = total > 0.0 ? retained / total :
            static_cast<double>(info.kept_middle) / static_cast<double>(middle);
    }

    std::size_t count = 0;
    for (std::size_t i = 0; i < length; ++i) {
        indices[count] = i;
        count += mask[i];
    }
    return {mask, indices.first(count), info};
}

} // namespace prompt_skip
