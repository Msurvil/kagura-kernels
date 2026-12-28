// SPDX-License-Identifier: MIT
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>

namespace ring_arena {

inline constexpr std::size_t max_alignment = 4096;
inline constexpr std::size_t default_alignment = alignof(std::max_align_t);

namespace detail {

inline constexpr std::size_t max_bytes =
    static_cast<std::size_t>((std::numeric_limits<std::ptrdiff_t>::max)());

constexpr bool valid_alignment(std::size_t alignment) noexcept {
    return alignment <= max_alignment && std::has_single_bit(alignment);
}

// Use the low address bits so no intermediate ever adds a mask to an address.
inline std::size_t padding(const std::byte* p, std::size_t alignment) noexcept {
    const auto mask = alignment - 1;
    return (alignment - (reinterpret_cast<std::uintptr_t>(p) & mask)) & mask;
}

class Storage {
public:
    explicit Storage(std::size_t size) noexcept {
        if (size && size <= max_bytes) {
            data_ = static_cast<std::byte*>(
                ::operator new(size, std::align_val_t{max_alignment}, std::nothrow));
            if (data_) {
                size_ = size;
                owned_ = true;
            }
        }
    }

    Storage(void* memory, std::size_t size) noexcept {
        const auto address = reinterpret_cast<std::uintptr_t>(memory);
        if (memory && size && size <= max_bytes &&
            size <= (std::numeric_limits<std::uintptr_t>::max)() - address) {
            data_ = static_cast<std::byte*>(memory);
            size_ = size;
        }
    }

    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;
    ~Storage() {
        if (owned_) {
            ::operator delete(data_, std::align_val_t{max_alignment});
        }
    }

    std::byte* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }

private:
    std::byte* data_ = nullptr;
    std::size_t size_ = 0;
    bool owned_ = false;
};

} // namespace detail

class FrameArena {
public:
    explicit FrameArena(std::size_t capacity) noexcept : storage_(capacity) {}
    FrameArena(void* memory, std::size_t capacity) noexcept : storage_(memory, capacity) {}

    [[nodiscard]] std::byte* allocate(std::size_t size,
                                      std::size_t alignment = default_alignment) noexcept {
        const auto space = remaining_bytes();
        if (!size || size > space || !detail::valid_alignment(alignment)) {
            return nullptr;
        }
        auto* const p = storage_.data() + used_;
        const auto pad = detail::padding(p, alignment);
        if (pad > space - size) {
            return nullptr;
        }
        used_ += pad + size;
        if (used_ > peak_) {
            peak_ = used_;
        }
        return p + pad;
    }

    void reset() noexcept {
        used_ = 0;
        ++epoch_;
    }

    class ScopedMark {
    public:
        explicit ScopedMark(FrameArena& arena) noexcept
            : arena_(arena), saved_(arena.used_), epoch_(arena.epoch_) {}
        ScopedMark(const ScopedMark&) = delete;
        ScopedMark& operator=(const ScopedMark&) = delete;
        ~ScopedMark() {
            if (arena_.epoch_ == epoch_) {
                arena_.used_ = saved_;
            }
        }

    private:
        FrameArena& arena_;
        std::size_t saved_;
        std::uint64_t epoch_;
    };

    [[nodiscard]] ScopedMark scoped_mark() noexcept { return ScopedMark(*this); }
    std::size_t capacity_bytes() const noexcept { return storage_.size(); }
    std::size_t used_bytes() const noexcept { return used_; }
    std::size_t peak_bytes() const noexcept { return peak_; }
    std::size_t remaining_bytes() const noexcept { return capacity_bytes() - used_; }

private:
    detail::Storage storage_;
    std::size_t used_ = 0;
    std::size_t peak_ = 0;
    std::uint64_t epoch_ = 0;
};

using ScopedMark = FrameArena::ScopedMark;

class RingScratch {
public:
    class Handle {
    public:
        Handle() = default;
        explicit operator bool() const noexcept { return data_ != nullptr; }
        std::byte* data() const noexcept { return data_; }
        std::size_t size() const noexcept { return size_; }

    private:
        friend class RingScratch;
        const RingScratch* owner_ = nullptr;
        std::byte* data_ = nullptr;
        std::size_t size_ = 0;
        std::size_t reserved_ = 0;
        std::uint64_t ticket_ = 0;
    };

    explicit RingScratch(std::size_t capacity) noexcept : storage_(capacity) {}
    RingScratch(void* memory, std::size_t capacity) noexcept : storage_(memory, capacity) {}

    [[nodiscard]] Handle acquire(std::size_t size,
                                 std::size_t alignment = default_alignment) noexcept {
        const auto space = remaining_bytes();
        if (!size || size > space || !detail::valid_alignment(alignment) ||
            next_ == (std::numeric_limits<std::uint64_t>::max)()) {
            return {};
        }

        // Free bytes begin at cursor_ and extend for exactly 'space' bytes modulo
        // capacity. Never split a payload across the physical end.
        const auto suffix = capacity_bytes() - cursor_;
        auto* const base = storage_.data();
        auto pad = detail::padding(base + cursor_, alignment);
        auto offset = cursor_;
        std::size_t gap = 0;
        if (size > suffix || pad > suffix - size) {
            if (suffix > space - size) {
                return {};
            }
            pad = detail::padding(base, alignment);
            offset = 0;
            gap = suffix;
        }
        if (pad > space - size - gap) {
            return {};
        }

        Handle h;
        h.owner_ = this;
        h.data_ = base + offset + pad;
        h.size_ = size;
        h.reserved_ = pad + size;
        h.ticket_ = next_++;
        if (gap) {
            // There can be only one pending wrap. Another wrap would have to
            // cross the oldest live allocation before reaching the old gap.
            wrapped_ticket_ = h.ticket_;
            wrap_gap_ = gap;
        }
        cursor_ = offset + pad + size;
        if (cursor_ == capacity_bytes()) {
            cursor_ = 0;
        }
        used_ += gap + h.reserved_;
        if (used_ > peak_) {
            peak_ = used_;
        }
        return h;
    }

    [[nodiscard]] bool release(const Handle& h) noexcept {
        if (h.owner_ != this || h.ticket_ != oldest_) {
            return false;
        }
        ++oldest_;
        used_ -= h.reserved_;
        if (oldest_ == wrapped_ticket_) {
            used_ -= wrap_gap_;
        }
        if (!used_) {
            cursor_ = 0;
        }
        return true;
    }

    std::size_t capacity_bytes() const noexcept { return storage_.size(); }
    std::size_t used_bytes() const noexcept { return used_; }
    std::size_t peak_bytes() const noexcept { return peak_; }
    std::size_t remaining_bytes() const noexcept { return capacity_bytes() - used_; }

private:
    detail::Storage storage_;
    std::size_t cursor_ = 0;
    std::size_t used_ = 0;
    std::size_t peak_ = 0;
    std::uint64_t oldest_ = 0;
    std::uint64_t next_ = 0;
    std::uint64_t wrapped_ticket_ = 0;
    std::size_t wrap_gap_ = 0;
};

#ifdef RING_ARENA_DEFAULT_REDZONES
inline constexpr bool default_redzones = RING_ARENA_DEFAULT_REDZONES != 0;
#else
inline constexpr bool default_redzones = false;
#endif

class SlabPool {
public:
    class Handle {
    public:
        Handle() = default;
        explicit operator bool() const noexcept { return owner_ != nullptr; }
        std::size_t index() const noexcept { return index_; }
        std::uint64_t generation() const noexcept { return generation_; }

    private:
        friend class SlabPool;
        const SlabPool* owner_ = nullptr;
        std::size_t index_ = 0;
        std::uint64_t generation_ = 0;
    };

    SlabPool(std::size_t block_size, std::size_t block_count,
             std::size_t alignment = default_alignment, bool redzones = default_redzones) noexcept
        : SlabPool(make_layout(block_size, block_count, alignment, redzones)) {}

    [[nodiscard]] Handle allocate() noexcept {
        if (head_ >= block_count() ||
            next_generation_ == (std::numeric_limits<std::uint64_t>::max)()) {
            return {};
        }
        auto& slot = header(head_);
        if (live(slot) || !guards_ok(head_)) {
            return {};
        }
        Handle h;
        h.owner_ = this;
        h.index_ = head_;
        h.generation_ = next_generation_++;
        slot.generation = h.generation_;
        head_ = slot.next;
        ++used_;
        if (used_ > peak_) {
            peak_ = used_;
        }
        return h;
    }

    [[nodiscard]] std::byte* get(Handle h) noexcept {
        return valid(h) ? payload(h.index_) : nullptr;
    }

    [[nodiscard]] const std::byte* get(Handle h) const noexcept {
        return valid(h) ? payload(h.index_) : nullptr;
    }

    [[nodiscard]] bool deallocate(Handle h) noexcept {
        if (!valid(h) || !guards_ok(h.index_)) {
            return false;
        }
        auto& slot = header(h.index_);
        slot.generation = 0;
        slot.next = head_;
        head_ = h.index_;
        --used_;
        return true;
    }

    [[nodiscard]] bool verify_integrity() const noexcept {
        if (!block_count()) {
            return false;
        }
        std::size_t active = 0;
        for (std::size_t i = 0; i < block_count(); ++i) {
            if (!guards_ok(i)) {
                return false;
            }
            active += live(header(i)) ? 1u : 0u;
        }
        if (active != used_) {
            return false;
        }
        // The list must reach the sentinel in exactly the number of free slots.
        // This also detects cycles without allocating a visited bitmap.
        auto current = head_;
        for (auto free = block_count() - active; free; --free) {
            if (current >= block_count() || live(header(current))) {
                return false;
            }
            current = header(current).next;
        }
        return current == block_count();
    }

    std::size_t block_size() const noexcept { return layout_.size; }
    std::size_t block_count() const noexcept { return layout_.count; }
    std::size_t capacity_bytes() const noexcept { return block_count() * block_size(); }
    std::size_t used_bytes() const noexcept { return used_ * block_size(); }
    std::size_t peak_bytes() const noexcept { return peak_ * block_size(); }
    std::size_t remaining_bytes() const noexcept { return capacity_bytes() - used_bytes(); }
    bool redzones_enabled() const noexcept { return layout_.guard != 0; }

private:
    // The free list is intrusive. Its link lives in each slot, even for 1-byte payloads.
    struct Header {
        std::uint64_t generation; // Zero identifies a free slot.
        std::size_t next;
    };

    inline static constexpr unsigned char canary_[] = {
        0xA5, 0x5A, 0xD3, 0x3D, 0xA5, 0x5A, 0xD3, 0x3D,
        0xA5, 0x5A, 0xD3, 0x3D, 0xA5, 0x5A, 0xD3, 0x3D
    };

    struct Layout {
        std::size_t size, count, guard, lead, stride;
    };

    static Layout make_layout(std::size_t size, std::size_t count, std::size_t alignment,
                              bool redzones) noexcept {
        if (!size || !count || !detail::valid_alignment(alignment)) {
            return {};
        }
        if (alignment < alignof(Header)) {
            alignment = alignof(Header);
        }
        const auto mask = alignment - 1;
        const auto guard = redzones ? sizeof(canary_) : 0;
        const auto prefix = sizeof(Header) + guard;
        // Align the first payload once. Subsequent payloads are a whole stride apart.
        const auto lead = (alignment - (prefix & mask)) & mask;
        if (size > detail::max_bytes - prefix - guard - mask) {
            return {};
        }
        const auto stride = (prefix + size + guard + mask) & ~mask;
        if (count > (detail::max_bytes - lead) / stride) {
            return {};
        }
        return {size, count, guard, lead, stride};
    }

    explicit SlabPool(Layout layout) noexcept
        : storage_(layout.lead + layout.stride * layout.count),
          layout_(storage_.data() ? layout : Layout{}) {
        for (std::size_t i = 0; i < block_count(); ++i) {
            ::new (slot_base(i)) Header{0, i + 1};
            if (redzones_enabled()) {
                auto* p = payload(i);
                std::memcpy(p - sizeof(canary_), canary_, sizeof(canary_));
                std::memcpy(p + block_size(), canary_, sizeof(canary_));
            }
        }
    }

    std::byte* slot_base(std::size_t i) const noexcept {
        return storage_.data() + layout_.lead + i * layout_.stride;
    }
    Header& header(std::size_t i) const noexcept {
        return *std::launder(reinterpret_cast<Header*>(slot_base(i)));
    }
    std::byte* payload(std::size_t i) const noexcept {
        return slot_base(i) + sizeof(Header) + layout_.guard;
    }
    static bool live(const Header& slot) noexcept { return slot.generation != 0; }
    bool valid(Handle h) const noexcept {
        return h.owner_ == this && h.generation_ != 0 && h.index_ < block_count() &&
               h.generation_ == header(h.index_).generation;
    }
    bool guards_ok(std::size_t i) const noexcept {
        if (!redzones_enabled()) {
            return true;
        }
        const auto* p = payload(i);
        return std::memcmp(p - sizeof(canary_), canary_, sizeof(canary_)) == 0 &&
               std::memcmp(p + block_size(), canary_, sizeof(canary_)) == 0;
    }

    detail::Storage storage_;
    Layout layout_;
    std::size_t head_ = 0;
    std::size_t used_ = 0;
    std::size_t peak_ = 0;
    std::uint64_t next_generation_ = 1;
};

} // namespace ring_arena
