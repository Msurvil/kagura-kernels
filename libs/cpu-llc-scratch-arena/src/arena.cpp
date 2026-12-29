#include "llc_scratch/arena.hpp"

#include <array>
#include <cstring>
#include <stdexcept>

namespace llc_scratch {
namespace {

constexpr std::array<unsigned char, 16> guard = {
    0xdb, 0x04, 0xa3, 0x72, 0xf9, 0x11, 0xce, 0x86,
    0x35, 0x98, 0x42, 0x5c, 0xe7, 0x62, 0x0d, 0xba
};

} // namespace

void ScratchArena::initialize(std::byte* base, std::size_t capacity, CoreLocation location) noexcept {
    static_assert(guard.size() == guard_bytes);
    base_ = base;
    capacity_ = capacity;
    location_ = location;
    std::memcpy(base_ - guard_bytes, guard.data(), guard_bytes);
    std::memcpy(base_ + capacity_, guard.data(), guard_bytes);
}

ScratchError ScratchArena::check_integrity() noexcept {
    if (std::memcmp(base_ - guard_bytes, guard.data(), guard_bytes) != 0 ||
        std::memcmp(base_ + capacity_, guard.data(), guard_bytes) != 0) {
        fault_ = ScratchError::guard_corrupt;
    }
    return fault_;
}

ScratchError ScratchArena::reset_round() noexcept {
    if (check_integrity() != ScratchError::none) {
        return fault_;
    }
    if (depth_ != 0) {
        return ScratchError::frame_active;
    }
    used_ = 0;
    return ScratchError::none;
}

ScratchFrame::~ScratchFrame() noexcept {
    if (arena_.check_integrity() == ScratchError::none) {
        if (arena_.depth_ == depth_) {
            arena_.used_ = mark_;
        } else {
            arena_.fault_ = ScratchError::frame_order;
        }
    }
    --arena_.depth_;
}

WorkerBinding::WorkerBinding(ScratchArena& arena) : arena_(arena) {
    if (current_ || arena_.bound_.test_and_set(std::memory_order_acquire)) {
        throw std::logic_error("thread or arena already bound");
    }
    current_ = &arena_;
}

WorkerBinding::~WorkerBinding() noexcept {
    current_ = nullptr;
    arena_.bound_.clear(std::memory_order_release);
}

} // namespace llc_scratch
