// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>

namespace tier_cache {

struct Key {
    std::uint32_t layer;
    std::uint32_t expert_id;
    friend constexpr bool operator==(Key, Key) = default;
};

inline constexpr std::uint32_t no_slot = std::numeric_limits<std::uint32_t>::max();
inline constexpr std::uint32_t max_victims = 64;

enum class Status {
    hit,
    admitted,
    filtered,      // admission policy preferred the current residents
    invalid_size,  // zero bytes
    size_mismatch, // the resident key identifies a different size
    no_space,      // cannot fit even after removing every evictable entry
    victim_limit   // would require more than max_victims in one operation
};

struct Result {
    Status status;
    std::uint32_t slot = no_slot;
    [[nodiscard]] bool resident() const noexcept { return slot != no_slot; }
};

struct Eviction {
    Key key;
    std::uint64_t bytes;
    std::uint32_t slot;
};

struct Entry {
    std::uint64_t bytes;
    std::uint32_t slot;
    bool pinned;
};

enum class Policy { hybrid, lru };

// Single-owner policy. All storage is allocated by the constructor.
// Slots identify resident payloads in the caller's storage.
template<Policy policy>
class Cache final {
public:
    Cache(std::uint64_t capacity_bytes, std::uint32_t max_entries);
    ~Cache();
    Cache(const Cache&) = delete;
    Cache& operator=(const Cache&) = delete;

    [[nodiscard]] Result access(Key key, std::uint64_t bytes) noexcept;
    // Bypasses frequency admission. Can also permanently pin an existing slot.
    [[nodiscard]] Result pin(Key key, std::uint64_t bytes) noexcept;
    [[nodiscard]] std::optional<Entry> lookup(Key key) const noexcept;
    // Ordered victims of the last access or pin, valid until the next mutation.
    [[nodiscard]] std::span<const Eviction> evictions() const noexcept;

    [[nodiscard]] std::uint64_t capacity_bytes() const noexcept;
    [[nodiscard]] std::uint64_t resident_bytes() const noexcept;
    [[nodiscard]] std::uint64_t pinned_bytes() const noexcept;
    [[nodiscard]] std::uint32_t resident_count() const noexcept;
    [[nodiscard]] std::uint64_t recency_target_bytes() const noexcept;

    // Linear-time diagnostic, separate from the policy hot path.
    [[nodiscard]] bool check_invariants() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

using HybridCache = Cache<Policy::hybrid>;
using LruCache = Cache<Policy::lru>;
extern template class Cache<Policy::hybrid>;
extern template class Cache<Policy::lru>;

} // namespace tier_cache
