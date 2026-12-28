// SPDX-License-Identifier: MIT
#include "aps/types.hpp"

namespace aps {

void Shape::validate_route(Layer layer, Route route) const {
    if (layer >= num_layers || route.size() != top_k) {
        throw std::invalid_argument("invalid layer or route length");
    }
    for (std::size_t i = 0; i < route.size(); ++i) {
        if (route[i] >= num_experts) {
            throw std::out_of_range("expert outside shape");
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (route[j] == route[i]) {
                throw std::invalid_argument("duplicate expert in route");
            }
        }
    }
}

} // namespace aps
