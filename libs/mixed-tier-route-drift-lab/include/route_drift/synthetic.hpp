#pragma once

#include "route_drift/tracker.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace route_drift {

struct Outlier {
    std::size_t channel{};
    float shift{};
};

struct Perturbation {
    float noise_sigma{};
    float scale{1.0f};
    std::optional<Outlier> outlier{};
    float quantization_step{};
};

// Generate a layer independently of call order. Buffers must be disjoint.
// The baseline stream depends only on seed and layer, never on the perturbation.
void generate_layer(std::uint64_t seed, std::size_t layer, std::size_t experts,
                    Perturbation perturbation, std::span<float> baseline,
                    std::span<float> quantized);

} // namespace route_drift
