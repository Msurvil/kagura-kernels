#pragma once

#include "token_pack/packing.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace token_pack::detail {

inline void check_context(std::uint32_t length) {
    if (length == 0 || length > max_context) {
        throw std::invalid_argument("context must be in [1, 32768]");
    }
}

inline std::uint32_t example_length(const Example& example) {
    if (example.input_ids.size() != example.loss_mask.size()) {
        throw std::invalid_argument("input IDs and loss mask must have equal lengths");
    }
    if (example.input_ids.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::length_error("example exceeds the source offset range");
    }
    return static_cast<std::uint32_t>(example.input_ids.size());
}

inline void check_mask(std::span<const std::uint8_t> mask) {
    if (std::any_of(mask.begin(), mask.end(), [](auto value) { return value > 1; })) {
        throw std::invalid_argument("loss mask must contain only zero and one");
    }
}

} // namespace token_pack::detail
