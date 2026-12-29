// SPDX-License-Identifier: MIT
#pragma once

#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <type_traits>
#include <utility>

namespace seqlock_rcu {

// One writer, any number of readers. Publish the constructed lock to readers
// before using it. No single attempt may span 2^63 completed writes.
template <class T>
    requires std::is_trivially_copyable_v<T>
class alignas(64) SeqLock {
    // Keep object representations (including padding) as bytes. Each atomic
    // transfers one whole word. The last word is zero-extended if necessary.
    struct alignas(std::uint64_t) Word {
        std::byte bytes[sizeof(std::uint64_t)];
    };
    static_assert(std::atomic<Word>::is_always_lock_free);
    static_assert(std::atomic<std::uint64_t>::is_always_lock_free);
    static constexpr std::size_t count = 1 + (sizeof(T) - 1) / sizeof(Word);
    using Image = Word[count];

    std::atomic<std::uint64_t> sequence_{0};
    std::atomic<Word> payload_[count]{};

    // Unroll small snapshots so their words can stay in registers. Limit
    // generated code for larger payloads.
    template <class F>
    static void for_each_word(F visit) noexcept {
        if constexpr (count <= 32) {
            [&]<std::size_t... I>(std::index_sequence<I...>) {
                (visit(I), ...);
            }(std::make_index_sequence<count>{});
        } else {
            for (std::size_t i = 0; i < count; ++i) {
                visit(i);
            }
        }
    }

    void store_image(const T& value) noexcept {
        Image image{};
        std::memcpy(image, std::addressof(value), sizeof(T));
        for_each_word([&](std::size_t i) {
            payload_[i].store(image[i], std::memory_order_relaxed);
        });
    }

    [[nodiscard]] bool load_image(Image& image) const noexcept {
        const auto before = sequence_.load(std::memory_order_acquire);
        if (before & 1U) {
            return false;
        }
        for_each_word([&](std::size_t i) {
            image[i] = payload_[i].load(std::memory_order_relaxed);
        });
        // If any word came from a later writer, its release fence synchronizes
        // with this fence through that word. Its odd marker must now be visible
        // (or superseded). The first acquire covers all earlier payload stores.
        std::atomic_thread_fence(std::memory_order_acquire);
        return sequence_.load(std::memory_order_relaxed) == before;
    }

public:
    SeqLock() noexcept(std::is_nothrow_default_constructible_v<T>)
        requires std::is_default_constructible_v<T>
        : SeqLock(T{}) {}

    explicit SeqLock(const T& initial) noexcept { store_image(initial); }

    void write(const T& value) noexcept {
        const auto previous = sequence_.load(std::memory_order_relaxed);
        sequence_.store(previous + 1, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        store_image(value);
        sequence_.store(previous + 2, std::memory_order_release);
    }

    // A failed attempt leaves out untouched. Never materialize a T from a
    // speculative image, which may contain invalid representations.
    [[nodiscard]] bool try_read(T& out) const noexcept {
        Image image;
        if (!load_image(image)) {
            return false;
        }
        std::memcpy(static_cast<void*>(std::addressof(out)), image, sizeof(T));
        return true;
    }

    [[nodiscard]] T read() const noexcept {
        Image image;
        while (!load_image(image)) {
        }
        if constexpr (sizeof(Image) == sizeof(T)) {
            return std::bit_cast<T>(image);
        } else {
            std::byte bytes[sizeof(T)];
            std::memcpy(bytes, image, sizeof(T));
            return std::bit_cast<T>(bytes);
        }
    }
};

} // namespace seqlock_rcu
