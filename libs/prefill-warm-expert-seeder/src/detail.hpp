#pragma once

#include "warm_seeder/histogram.hpp"

#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>

namespace warm_seeder::detail {

inline std::size_t cells(std::size_t layers, std::size_t experts) {
    if (layers == 0 || experts == 0 ||
        experts - 1 > std::numeric_limits<ExpertId>::max()) {
        throw std::invalid_argument("invalid layer or expert count");
    }
    if (layers > std::numeric_limits<std::size_t>::max() / experts) {
        throw std::length_error("layer and expert product overflows");
    }
    return layers * experts;
}

// Nonzero marks exclude IDs. Restore the original marks on success or failure.
inline bool unique_ids(std::span<const ExpertId> ids,
                       std::span<unsigned char> scratch) noexcept {
    std::size_t marked = 0;
    for (auto id : ids) {
        if (id >= scratch.size() || scratch[id]) {
            break;
        }
        scratch[id] = 1;
        ++marked;
    }
    for (auto id : ids.first(marked)) {
        scratch[id] = 0;
    }
    return marked == ids.size();
}

} // namespace warm_seeder::detail
