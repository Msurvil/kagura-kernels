// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace consistent_hash {

using NodeId = std::uint32_t;

struct Node {
    NodeId id;
    std::uint32_t weight = 1;
};

namespace detail {
// SplitMix64's bijective mixing steps keep distinct packed (ID, replica) pairs
// distinct on the ring. All arithmetic here wraps at exactly 64 bits.
constexpr std::uint64_t mix(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
} // namespace detail

// Mix FNV-1a so that even a change in the final byte spreads across the ring.
[[nodiscard]] constexpr std::uint64_t hash_prefix(std::string_view bytes) noexcept {
    std::uint64_t hash = 14695981039346656037ULL;
    for (const char byte : bytes) {
        hash ^= static_cast<unsigned char>(byte);
        hash *= 1099511628211ULL;
    }
    return detail::mix(hash);
}

class ConsistentHashRing {
public:
    // Each unit of weight gets the same number of independently placed points.
    explicit ConsistentHashRing(std::span<const Node> nodes,
                                std::uint32_t replicas_per_weight = 1024);

    [[nodiscard]] std::optional<NodeId> route(std::uint64_t prefix_hash) const noexcept;
    [[nodiscard]] std::vector<NodeId> route_top_k(std::uint64_t prefix_hash,
                                                  std::size_t k) const;

    // Loads and optional hard limits are in constructor order. A zero limit drains
    // a worker. The weighted cap includes the incoming request. No counter is mutated.
    [[nodiscard]] std::optional<NodeId> route_bounded(
        std::uint64_t prefix_hash, std::span<const std::uint32_t> active_loads,
        double cap_factor, std::span<const std::uint32_t> limits = {}) const;

private:
    struct Point {
        std::uint64_t position;
        std::size_t node;
    };

    [[nodiscard]] std::size_t successor(std::uint64_t prefix_hash) const noexcept;

    std::vector<Node> nodes_;
    std::vector<Point> points_;
};

class MaglevRouter {
public:
    // Equal shares. The table size must be prime and at least the number of IDs.
    explicit MaglevRouter(std::span<const NodeId> ids, std::uint32_t table_size = 65537);

    [[nodiscard]] std::optional<NodeId> route(std::uint64_t prefix_hash) const noexcept {
        if (table_.empty()) {
            return std::nullopt;
        }
        return table_[prefix_hash % table_.size()];
    }

private:
    std::vector<NodeId> table_;
};

} // namespace consistent_hash
