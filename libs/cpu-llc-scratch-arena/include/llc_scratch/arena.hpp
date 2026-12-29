#pragma once

#include "llc_scratch/topology.hpp"

#include <atomic>
#include <bit>
#include <cstddef>
#include <limits>
#include <new>
#include <type_traits>

namespace llc_scratch {

inline constexpr std::size_t line_bytes = 64;
inline constexpr std::size_t isolation_bytes = 128;
inline constexpr std::size_t slab_alignment = 4096;

enum class ScratchError {
    none,
    invalid_count,
    invalid_alignment,
    size_overflow,
    exhausted,
    frame_active,
    frame_order,
    guard_corrupt
};

template<class T>
struct Allocation {
    T* data;
    ScratchError error;

    [[nodiscard]] explicit operator bool() const noexcept { return data != nullptr; }
};

class alignas(isolation_bytes) ScratchArena final {
public:
    ScratchArena(const ScratchArena&) = delete;
    ScratchArena& operator=(const ScratchArena&) = delete;

    // Start an uninitialized array's lifetime. No constructors or destructors
    // need to run when an entire frame is discarded.
    template<class T>
        requires (std::is_trivial_v<T> && std::is_trivially_default_constructible_v<T>
                  && !std::is_array_v<T> && !std::is_const_v<T> && !std::is_volatile_v<T>)
    [[nodiscard]] Allocation<T> alloc(std::size_t count,
                                      std::size_t alignment = alignof(T)) noexcept {
        if (fault_ != ScratchError::none) {
            return {nullptr, fault_};
        }
        if (count == 0) {
            return {nullptr, ScratchError::invalid_count};
        }
        if (!std::has_single_bit(alignment) || alignment > slab_alignment ||
            alignof(T) > slab_alignment) {
            return {nullptr, ScratchError::invalid_alignment};
        }
        if (count > (std::numeric_limits<std::size_t>::max)() / sizeof(T)) {
            return {nullptr, ScratchError::size_overflow};
        }
        constexpr auto minimum = alignof(T) > line_bytes ? alignof(T) : line_bytes;
        const auto effective = alignment > minimum ? alignment : minimum;
        // base_ begins on a slab boundary. Compute padding modulo the alignment
        // and subtract from remaining space before adding anything to used_.
        const auto padding = (std::size_t{0} - used_) & (effective - 1);
        const auto available = capacity_ - used_;
        const auto bytes = count * sizeof(T);
        if (padding > available || bytes > available - padding) {
            return {nullptr, ScratchError::exhausted};
        }
        auto* storage = base_ + used_ + padding;
        used_ += padding + bytes;
        return {::new (static_cast<void*>(storage)) T[count], ScratchError::none};
    }

    [[nodiscard]] ScratchError reset_round() noexcept;
    [[nodiscard]] ScratchError check_integrity() noexcept;
    [[nodiscard]] std::size_t used() const noexcept { return used_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] CoreLocation location() const noexcept { return location_; }

private:
    friend class PerCoreScratchPool;
    friend class ScratchFrame;
    friend class WorkerBinding;
    friend struct ArenaTestAccess;
    ScratchArena() = default;

    static constexpr std::size_t guard_bytes = 16;
    void initialize(std::byte* base, std::size_t capacity, CoreLocation location) noexcept;

    std::byte* base_{};
    std::size_t capacity_{};
    std::size_t used_{};
    std::size_t depth_{};
    CoreLocation location_{};
    ScratchError fault_{};
    std::atomic_flag bound_{};
};

// The pool must outlive all frames. Close frames in reverse creation order.
class ScratchFrame final {
public:
    explicit ScratchFrame(ScratchArena& arena) noexcept
        : arena_(arena), mark_(arena.used_), depth_(++arena.depth_) {}
    ~ScratchFrame() noexcept;
    ScratchFrame(const ScratchFrame&) = delete;
    ScratchFrame& operator=(const ScratchFrame&) = delete;

private:
    ScratchArena& arena_;
    std::size_t mark_;
    std::size_t depth_;
};

// Bind once on worker startup. The thread-local lookup needs no synchronization.
class WorkerBinding final {
public:
    explicit WorkerBinding(ScratchArena& arena);
    ~WorkerBinding() noexcept;
    WorkerBinding(const WorkerBinding&) = delete;
    WorkerBinding& operator=(const WorkerBinding&) = delete;

    [[nodiscard]] static ScratchArena* current() noexcept { return current_; }

private:
    inline static thread_local ScratchArena* current_ = nullptr;
    ScratchArena& arena_;
};

} // namespace llc_scratch
