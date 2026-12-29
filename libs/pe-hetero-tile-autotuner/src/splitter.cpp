#include "pe_tile/splitter.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace pe_tile {
namespace {

using Size = std::size_t;

Size ceil_div(Size n, Size d) noexcept {
    return n / d + (n % d != 0);
}

// Number assigned to the first i workers in an even split.
Size prefix(Size blocks, Size workers, Size i) noexcept {
    return (blocks / workers) * i + std::min(blocks % workers, i);
}

// Bound before converting. Even SIZE_MAX can round up in floating point.
Size capped_count(double count, Size limit) noexcept {
    return count >= static_cast<double>(limit) ? limit : static_cast<Size>(count);
}

Size capacity(Size per_worker, Size workers, Size limit) noexcept {
    return per_worker > limit / workers ? limit : per_worker * workers;
}

Size p_share(Size blocks, Team team, double weight) noexcept {
    const auto [p, e, ratio] = team;
    if (p == 0 || e == 0 || ratio == 1.0) {
        return prefix(blocks, p + e, p);
    }

    // The ideal continuous time is in E-blocks. Either every E worker
    // finishes within floor(time), or at least one needs the next block.
    const double time = static_cast<double>(blocks) / weight;
    const Size e_floor = capped_count(time, blocks);
    const Size left = blocks - capacity(e_floor, e, blocks);
    const double next_time = static_cast<double>(e_floor) + 1.0;
    if (static_cast<double>(ceil_div(left, p)) / ratio < next_time) {
        return left;
    }

    // Fit within the next E completion if possible. If neither tier has
    // enough capacity by then, overflow onto P: its next block finishes
    // before a second extra E block could finish.
    const Size p_needed = left > e ? left - e : 0;
    const Size p_limit = capped_count(ratio * next_time, blocks);
    const Size target = capped_count(std::round(time * ratio * static_cast<double>(p)), blocks);
    return std::max(p_needed, std::min(target, capacity(p_limit, p, blocks)));
}

} // namespace

HeteroTileSplitter::HeteroTileSplitter(Size rows, Size row_align, Team team)
    : rows_(rows), align_(row_align), team_(team) {
    const auto [p, e, ratio] = team;
    if (align_ == 0 || (p == 0 && e == 0) ||
        p > std::numeric_limits<Size>::max() - e || !(ratio >= 1.0 && ratio <= 4.0)) {
        throw std::invalid_argument("invalid alignment, team size or P/E ratio");
    }

    workers_ = p + e;
    blocks_ = ceil_div(rows_, align_);
    const double weight = static_cast<double>(p) * ratio + static_cast<double>(e);
    p_blocks_ = p_share(blocks_, team_, weight);
    e_fraction_ = 0.5 / weight;
    p_fraction_ = ratio * e_fraction_;
}

Tile HeteroTileSplitter::range(Size first, Size last) const noexcept {
    // Only the very last block can be partial. Its rounded-up endpoint
    // might not fit in size_t, even though the original row count does.
    const Size begin = first == blocks_ ? rows_ : first * align_;
    const Size end = last == blocks_ ? rows_ : last * align_;
    return {begin, end - begin};
}

Tile HeteroTileSplitter::static_tile(Size slot) const noexcept {
    if (slot >= workers_) {
        return {rows_, 0};
    }
    const bool fast = slot < team_.p_workers;
    const Size offset = fast ? 0 : p_blocks_;
    const Size count = fast ? p_blocks_ : blocks_ - p_blocks_;
    const Size group = fast ? team_.p_workers : team_.e_workers;
    const Size index = fast ? slot : slot - team_.p_workers;
    return range(offset + prefix(count, group, index),
                 offset + prefix(count, group, index + 1));
}

Tile HeteroTileSplitter::claim(Size slot) noexcept {
    if (slot >= workers_) {
        return {rows_, 0};
    }
    const double fraction = slot < team_.p_workers ? p_fraction_ : e_fraction_;
    Size first = next_.load(std::memory_order_relaxed);
    while (first < blocks_) {
        const Size left = blocks_ - first;
        const Size take = workers_ == 1 ? left :
            static_cast<Size>(std::ceil(static_cast<double>(left) * fraction));
        // This cursor only allocates disjoint indices. Publishing results
        // and synchronizing the next job are the caller's responsibility.
        if (next_.compare_exchange_weak(first, first + take, std::memory_order_relaxed)) {
            return range(first, first + take);
        }
    }
    return {rows_, 0};
}

} // namespace pe_tile
