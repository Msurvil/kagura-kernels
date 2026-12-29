#pragma once

#include <draft_tree/tree.hpp>

namespace draft_tree::detail {

constexpr Error check_parent(std::size_t node, Parent parent, std::size_t count) noexcept {
    if (node == 0) {
        return parent == -1 ? Error::none : Error::invalid_root;
    }
    if (parent == -1) {
        return Error::invalid_root;
    }
    if (parent < 0 || static_cast<std::size_t>(parent) >= count) {
        return Error::invalid_parent;
    }
    // Strict descent along every link rules out cycles and disconnected components.
    return static_cast<std::size_t>(parent) < node ? Error::none : Error::not_topological;
}

} // namespace draft_tree::detail
