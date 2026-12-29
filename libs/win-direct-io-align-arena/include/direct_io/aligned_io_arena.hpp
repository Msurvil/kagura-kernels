#pragma once

#include <cstddef>
#include <memory>
#include <span>

namespace direct_io {

inline constexpr std::size_t block_alignment = 4096;

namespace detail {
struct ArenaState;
}

// Exclusive access to a single block. The underlying slab stays alive until
// both the arena and its last outstanding lease have been destroyed.
class IoLease {
public:
    IoLease() noexcept = default;
    ~IoLease();
    IoLease(const IoLease&) = delete;
    IoLease& operator=(const IoLease&) = delete;
    IoLease(IoLease&& other) noexcept;
    IoLease& operator=(IoLease&& other) noexcept;

    [[nodiscard]] explicit operator bool() const noexcept { return state_ != nullptr; }
    [[nodiscard]] std::byte* data() const noexcept;
    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] std::span<std::byte> bytes() const noexcept { return {data(), size()}; }
    void reset() noexcept;

private:
    friend class AlignedIoArena;
    IoLease(const std::shared_ptr<detail::ArenaState>& state, std::size_t index) noexcept;

    std::shared_ptr<detail::ArenaState> state_;
    std::size_t index_ = 0;
};

class AlignedIoArena {
public:
    // block_size must be a positive multiple of block_alignment.
    AlignedIoArena(std::size_t block_size, std::size_t block_count);
    AlignedIoArena(const AlignedIoArena&) = delete;
    AlignedIoArena& operator=(const AlignedIoArena&) = delete;

    [[nodiscard]] std::size_t block_size() const noexcept;
    [[nodiscard]] std::size_t block_count() const noexcept;
    [[nodiscard]] std::size_t available() const noexcept;

    // Returns an empty lease on exhaustion. Never waits for a block to be freed.
    [[nodiscard]] IoLease try_acquire() noexcept;

private:
    std::shared_ptr<detail::ArenaState> state_;
};

} // namespace direct_io
