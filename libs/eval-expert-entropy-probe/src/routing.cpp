#include "entropy_probe/routing.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace entropy_probe {

Probe::Probe(std::size_t layers, std::size_t experts, bool split_phases)
    : layers_(layers), experts_(experts), split_(split_phases), stride_(0) {
    if (layers == 0 || experts == 0) {
        throw std::invalid_argument("layers and experts must be positive");
    }
    const std::size_t banks = split_ ? 3 : 1;
    if (experts >= data_.max_size() / layers / banks) {
        throw std::length_error("routing table exceeds storage limits");
    }
    stride_ = banks * (experts + 1);
    data_.resize(layers * stride_);
}

bool Probe::accepts(std::size_t layer, Phase phase) const noexcept {
    return layer < layers_ && !data_.empty() &&
           (phase == Phase::prefill || phase == Phase::decode ||
            (!split_ && phase == Phase::all));
}

bool Probe::record(std::size_t layer, std::size_t expert, Phase phase, Count weight) noexcept {
    if (expert >= experts_ || !accepts(layer, phase)) {
        return false;
    }
    Count* all = data_.data() + layer * stride_;
    // Every bin and phase total is bounded by the aggregate total.
    if (weight > std::numeric_limits<Count>::max() - all[0]) {
        return false;
    }
    all[0] += weight;
    all[expert + 1] += weight;
    if (split_) {
        Count* selected = all + static_cast<std::size_t>(phase) * (experts_ + 1);
        selected[0] += weight;
        selected[expert + 1] += weight;
    }
    return true;
}

bool Probe::add_histogram(std::size_t layer, std::span<const Count> bins, Phase phase) noexcept {
    if (bins.size() != experts_ || !accepts(layer, phase)) {
        return false;
    }
    Count* all = data_.data() + layer * stride_;
    const Count space = std::numeric_limits<Count>::max() - all[0];
    Count sum = 0;
    for (Count value : bins) {
        if (value > space - sum) {
            return false;
        }
        sum += value;
    }
    Count* selected = split_ ? all + static_cast<std::size_t>(phase) * (experts_ + 1) : nullptr;
    all[0] += sum;
    if (selected) {
        selected[0] += sum;
    }
    for (std::size_t i = 0; i < experts_; ++i) {
        const Count value = bins[i]; // The input may be a view of this layer.
        all[i + 1] += value;
        if (selected) {
            selected[i + 1] += value;
        }
    }
    return true;
}

void Probe::clear() noexcept {
    std::fill(data_.begin(), data_.end(), Count{0});
}

const Count* Probe::row(std::size_t layer, Phase phase) const {
    if (layer >= layers_ || data_.empty()) {
        throw std::out_of_range("layer outside probe");
    }
    if (phase != Phase::all && (!split_ || (phase != Phase::prefill && phase != Phase::decode))) {
        throw std::invalid_argument("phase unavailable");
    }
    return data_.data() + layer * stride_ + static_cast<std::size_t>(phase) * (experts_ + 1);
}

std::span<const Count> Probe::counts(std::size_t layer, Phase phase) const {
    return {row(layer, phase) + 1, experts_};
}

Count Probe::total(std::size_t layer, Phase phase) const {
    return *row(layer, phase);
}

} // namespace entropy_probe
