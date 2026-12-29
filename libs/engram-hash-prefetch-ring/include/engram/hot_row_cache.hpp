// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace engram {

struct CacheStats {
    std::uint64_t hits{};
    std::uint64_t misses{};
    std::uint64_t evictions{};
};

// Single-owner cache. Only get() contributes to hit and miss counters.
class HotRowCache {
public:
    HotRowCache(std::size_t capacity, std::size_t row_bytes);

    // An empty span signals a miss. A hit remains valid until the row is replaced.
    [[nodiscard]] std::span<const std::byte> get(std::uint64_t row) noexcept;
    // Returns false for a payload of the wrong size, leaving the cache untouched.
    [[nodiscard]] bool put(std::uint64_t row, std::span<const std::byte> payload) noexcept;
    [[nodiscard]] CacheStats stats() const noexcept { return stats_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return nodes_.size(); }

private:
    using Index = std::uint32_t;
    static constexpr Index none = UINT32_MAX;
    static constexpr Index branch_tag = Index{1} << 31;
    static constexpr Index probes = 8;

    struct Node {
        std::uint64_t row{};
        Index prev{none};
        Index next{none};
        Index slot{none};
    };

    // Overflow is a compressed binary trie. Each edge tests a strictly lower
    // bit, so even adversarial input takes at most 64 branch visits per walk.
    struct Branch {
        Index child[2]{};
        unsigned bit{};
    };
    static unsigned side(std::uint64_t row, unsigned bit) noexcept;
    [[nodiscard]] Index home(std::uint64_t row) const noexcept;
    [[nodiscard]] Index find(std::uint64_t row) const noexcept;
    [[nodiscard]] Index leaf(std::uint64_t row) const noexcept;
    void insert(Index node) noexcept;
    void erase(Index node) noexcept;
    void promote(Index node) noexcept;

    std::vector<Node> nodes_;
    std::vector<Index> slots_;
    std::vector<Branch> branches_;
    std::vector<std::byte> data_;
    std::size_t row_bytes_;
    Index mask_{};
    Index size_{};
    Index first_{none};
    Index last_{none};
    Index root_{none};
    Index free_branch_{none};
    CacheStats stats_{};
};

} // namespace engram
