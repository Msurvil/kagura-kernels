#include "draft_kv/plan.hpp"
#include "slots.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace draft_kv {
namespace {

std::size_t checked_capacity(std::size_t k) {
    if (k == 0) {
        throw std::invalid_argument("max_draft must be positive");
    }
    if (k > std::numeric_limits<std::size_t>::max() - k / 2) {
        throw std::length_error("move capacity overflow");
    }
    return k;
}

} // namespace

branch_plan::branch_plan(std::size_t max_draft)
    : source_(checked_capacity(max_draft)), used_(max_draft),
      moves_(max_draft + max_draft / 2) {}

status branch_plan::build(std::size_t window_size, std::size_t base_head,
                          std::size_t draft_length,
                          std::span<const std::size_t> accepted) noexcept {
    count_ = 0;
    if (base_head >= window_size || draft_length > window_size ||
        draft_length > capacity()) {
        return status::invalid_layout;
    }
    const auto n = accepted.size();
    if (n > draft_length) {
        return status::invalid_length;
    }
    if (n == 0) {
        return status::ok;
    }

    const auto first = detail::advance_slot(base_head, 1, window_size);
    std::fill_n(used_.begin(), draft_length, 0);
    for (std::size_t i = 0; i < n; ++i) {
        if (accepted[i] >= window_size) {
            return status::invalid_slot;
        }
        const auto src = detail::distance_to(first, accepted[i], window_size);
        if (src >= draft_length) {
            return status::invalid_slot;
        }
        if (used_[src]) {
            return status::duplicate_slot;
        }
        used_[src] = 1;
        source_[i] = src;
    }

    const auto slot = [=](std::size_t offset) {
        return detail::advance_slot(first, offset, window_size);
    };
    const auto done = draft_length; // outside the valid source offsets
    // A sink is safe to overwrite. Follow incoming edges backwards until
    // reaching a source outside the destination prefix.
    for (std::size_t i = 0; i < n; ++i) {
        if (used_[i]) {
            continue;
        }
        auto dst = i;
        while (dst < n) {
            const auto src = source_[dst];
            moves_[count_++] = {slot(src), slot(dst)};
            source_[dst] = done;
            dst = src;
        }
    }

    // Only disjoint cycles remain. Each nontrivial cycle needs one extra
    // save, so the total number of copies is at most n + floor(n / 2).
    const auto scratch = window_size;
    for (std::size_t i = 0; i < n; ++i) {
        if (source_[i] == done || source_[i] == i) {
            continue;
        }
        moves_[count_++] = {slot(i), scratch};
        auto dst = i;
        while (source_[dst] != i) {
            const auto src = source_[dst];
            moves_[count_++] = {slot(src), slot(dst)};
            source_[dst] = done;
            dst = src;
        }
        moves_[count_++] = {scratch, slot(dst)};
        source_[dst] = done;
    }
    return status::ok;
}

} // namespace draft_kv
