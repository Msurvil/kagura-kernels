#pragma once

#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>

namespace shmipc {

enum class Status {
    Ok, Empty, Full, PayloadTooLarge, BufferTooSmall,
    NotReady, TimedOut, PeerDisconnected
};

struct MessageInfo {
    std::uint64_t sequence{};
    std::uint32_t size{};
};

inline constexpr std::size_t cache_line = 64;
static_assert(std::atomic<std::uint64_t>::is_always_lock_free);

// Exactly one producer owns tail, exactly one consumer owns head.
// Unsigned distance and a power-of-two mask work across counter rollover.
template<std::size_t Capacity, std::size_t PayloadBytes>
class SpscRing {
    static_assert(std::has_single_bit(Capacity));
    static_assert(PayloadBytes > 0 && PayloadBytes <= std::numeric_limits<std::uint32_t>::max());

    struct alignas(cache_line) Cursor {
        std::atomic<std::uint64_t> value;
    };
    struct alignas(cache_line) Slot {
        MessageInfo info;
        std::array<std::byte, PayloadBytes> bytes;
    };

    Cursor head_;
    Cursor tail_;
    std::array<Slot, Capacity> slots_;

public:
    static constexpr auto capacity = Capacity;
    static constexpr auto payload_bytes = PayloadBytes;

    explicit SpscRing(std::uint64_t initial_position = 0) noexcept
        : head_{initial_position}, tail_{initial_position} {}

    [[nodiscard]] Status try_push(std::span<const std::byte> payload) noexcept {
        if (payload.size() > PayloadBytes) {
            return Status::PayloadTooLarge;
        }
        const auto pos = tail_.value.load(std::memory_order_relaxed);
        if (pos - head_.value.load(std::memory_order_acquire) >= Capacity) {
            return Status::Full;
        }
        auto& slot = slots_[pos & (Capacity - 1)];
        slot.info = {pos + 1, static_cast<std::uint32_t>(payload.size())};
        if (!payload.empty()) {
            std::memcpy(slot.bytes.data(), payload.data(), payload.size());
        }
        tail_.value.store(pos + 1, std::memory_order_release);
        return Status::Ok;
    }

    // On BufferTooSmall the caller gets the required size and can retry.
    [[nodiscard]] Status try_pop(std::span<std::byte> buffer, MessageInfo& info) noexcept {
        const auto pos = head_.value.load(std::memory_order_relaxed);
        if (pos == tail_.value.load(std::memory_order_acquire)) {
            return Status::Empty;
        }
        const auto& slot = slots_[pos & (Capacity - 1)];
        info = slot.info;
        if (buffer.size() < info.size) {
            return Status::BufferTooSmall;
        }
        if (info.size != 0) {
            std::memcpy(buffer.data(), slot.bytes.data(), info.size);
        }
        head_.value.store(pos + 1, std::memory_order_release);
        return Status::Ok;
    }
};

using RequestRing = SpscRing<1024, 256>;
using ResponseRing = SpscRing<1024, 256>;

} // namespace shmipc
