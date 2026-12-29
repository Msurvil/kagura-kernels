#include "llc_scratch/pool.hpp"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace llc_scratch {

void PerCoreScratchPool::SlabDeleter::operator()(std::byte* p) const noexcept {
    ::operator delete[](p, std::align_val_t{slab_alignment});
}

PerCoreScratchPool::PerCoreScratchPool(std::size_t worker_count, std::size_t bytes_per_worker)
    : size_(worker_count) {
    initialize(detect_cores(), bytes_per_worker);
}

PerCoreScratchPool::PerCoreScratchPool(std::span<const CoreLocation> placements,
                                       std::size_t bytes_per_worker)
    : size_(placements.size()) {
    initialize(placements, bytes_per_worker);
}

void PerCoreScratchPool::initialize(std::span<const CoreLocation> placements,
                                    std::size_t bytes_per_worker) {
    if (size_ == 0 || bytes_per_worker == 0) {
        throw std::invalid_argument("worker count and scratch capacity must be positive");
    }

    // The prefix guard occupies the preceding 128-byte sector. Leave this
    // sector entirely outside the previous worker's data and suffix guard.
    constexpr auto limit = static_cast<std::size_t>((std::numeric_limits<std::ptrdiff_t>::max)());
    constexpr auto extra = isolation_bytes + ScratchArena::guard_bytes + slab_alignment - 1;
    if (bytes_per_worker > limit - extra) {
        throw std::length_error("scratch capacity overflow");
    }
    stride_ = (bytes_per_worker + extra) & ~(slab_alignment - 1);
    if (size_ > (limit - slab_alignment) / stride_) {
        throw std::length_error("scratch pool size overflow");
    }
    const auto total = slab_alignment + size_ * stride_;
    auto* raw = ::operator new[](total, std::align_val_t{slab_alignment});
    slab_.reset(::new (raw) std::byte[total]);
    arenas_.reset(new ScratchArena[size_]);

    // Stable worker IDs, including when several workers share a core.
    std::vector<std::size_t> order(size_);
    std::iota(order.begin(), order.end(), std::size_t{0});
    const auto location = [placements](std::size_t w) {
        return placements[w % placements.size()];
    };
    std::sort(order.begin(), order.end(), [location](std::size_t a, std::size_t b) {
        return location(a) == location(b) ? a < b : location(a) < location(b);
    });
    for (std::size_t slot = 0; slot < size_; ++slot) {
        const auto id = order[slot];
        auto* base = slab_.get() + slab_alignment + slot * stride_;
        arenas_[id].initialize(base, bytes_per_worker, location(id));
    }
}

ScratchArena& PerCoreScratchPool::worker(std::size_t id) {
    if (id >= size_) {
        throw std::out_of_range("invalid scratch worker index");
    }
    return arenas_[id];
}

} // namespace llc_scratch
