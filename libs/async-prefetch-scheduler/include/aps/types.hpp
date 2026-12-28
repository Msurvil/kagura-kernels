// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace aps {

using Layer = std::uint32_t;
using Expert = std::uint32_t;
using Route = std::span<const Expert>;

struct Shape {
    Layer num_layers;
    Expert num_experts;
    Expert top_k;

    bool operator==(const Shape&) const = default;
    void validate() const {
        if (!num_layers || !num_experts || !top_k || top_k > num_experts) {
            throw std::invalid_argument("expected positive dimensions and top_k <= num_experts");
        }
    }
    void validate_route(Layer layer, Route route) const;
};

struct Key {
    Layer layer;
    Expert expert;

    bool operator==(const Key&) const = default;
};

} // namespace aps
