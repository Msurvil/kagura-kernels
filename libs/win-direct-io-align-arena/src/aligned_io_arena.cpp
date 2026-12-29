#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cstdlib>
#endif

#include "direct_io/aligned_io_arena.hpp"

#include <cstdint>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <utility>

namespace direct_io {
namespace {

struct SlabDeleter {
    void operator()(std::byte* slab) const noexcept {
#ifdef _WIN32
        ::VirtualFree(slab, 0, MEM_RELEASE);
#else
        std::free(slab);
#endif
    }
};

using Slab = std::unique_ptr<std::byte[], SlabDeleter>;

Slab allocate_slab(std::size_t bytes) {
#ifdef _WIN32
    void* storage = ::VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!storage) {
        throw std::bad_alloc{};
    }
#else
    void* storage = nullptr;
    if (::posix_memalign(&storage, block_alignment, bytes) != 0) {
        throw std::bad_alloc{};
    }
#endif
    // Start the array lifetime without clearing the slab.
    Slab slab{::new (storage) std::byte[bytes]};
    if (reinterpret_cast<std::uintptr_t>(slab.get()) % block_alignment != 0) {
        throw std::bad_alloc{};
    }
    return slab;
}

} // namespace

struct detail::ArenaState {
    ArenaState(std::size_t size, std::size_t count)
        : block_size(size), block_count(count), slab(allocate_slab(size * count)),
          free_indices(std::make_unique_for_overwrite<std::size_t[]>(count)), free_count(count) {
        for (std::size_t i = 0; i < count; ++i) {
            free_indices[i] = count - 1 - i;
        }
    }

    const std::size_t block_size;
    const std::size_t block_count;
    const Slab slab;

    // Only the stack and its depth need synchronization. No allocator metadata
    // shares storage with bytes that a read can overwrite.
    std::mutex mutex;
    const std::unique_ptr<std::size_t[]> free_indices;
    std::size_t free_count;
};

AlignedIoArena::AlignedIoArena(std::size_t block_size, std::size_t block_count) {
    if (block_size == 0 || block_size % block_alignment != 0 || block_count == 0) {
        throw std::invalid_argument("expected a positive 4096-byte multiple and a positive count");
    }
    constexpr auto max_bytes = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (block_count > max_bytes / block_size) {
        throw std::length_error("slab exceeds addressable array size");
    }
    state_ = std::make_shared<detail::ArenaState>(block_size, block_count);
}

std::size_t AlignedIoArena::block_size() const noexcept {
    return state_->block_size;
}

std::size_t AlignedIoArena::block_count() const noexcept {
    return state_->block_count;
}

std::size_t AlignedIoArena::available() const noexcept {
    const std::lock_guard lock(state_->mutex);
    return state_->free_count;
}

IoLease AlignedIoArena::try_acquire() noexcept {
    std::size_t index;
    {
        const std::lock_guard lock(state_->mutex);
        if (state_->free_count == 0) {
            return {};
        }
        index = state_->free_indices[--state_->free_count];
    }
    return IoLease(state_, index);
}

IoLease::IoLease(const std::shared_ptr<detail::ArenaState>& state, std::size_t index) noexcept
    : state_(state), index_(index) {}

IoLease::~IoLease() {
    reset();
}

IoLease::IoLease(IoLease&& other) noexcept
    : state_(std::move(other.state_)), index_(other.index_) {}

IoLease& IoLease::operator=(IoLease&& other) noexcept {
    if (this != &other) {
        reset();
        state_ = std::move(other.state_);
        index_ = other.index_;
    }
    return *this;
}

std::byte* IoLease::data() const noexcept {
    return state_ ? state_->slab.get() + index_ * state_->block_size : nullptr;
}

std::size_t IoLease::size() const noexcept {
    return state_ ? state_->block_size : 0;
}

void IoLease::reset() noexcept {
    if (state_) {
        {
            const std::lock_guard lock(state_->mutex);
            state_->free_indices[state_->free_count++] = index_;
        }
        // Destruction of the last shared owner must happen outside the lock.
        state_.reset();
    }
}

} // namespace direct_io
