#pragma once

#include "spec_kv/page_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <string>

namespace spec_kv {

class SpecSession;

struct MatchResult {
    std::size_t matched_tokens{0U};
    std::size_t page_count{0U};
    bool complete{false};
};

struct TreeAudit {
    bool ok{false};
    std::size_t nodes{0U};
    std::size_t pages{0U};
    std::size_t leaves{0U};
};

// Counts unique frames held by sessions or explicit pins, and eligible leaves.
// branch_count and max_depth describe cached paths. active_branches counts sessions.
struct TreeStats {
    std::size_t total_pages{0U};
    std::size_t free_pages{0U};
    std::size_t pinned_pages{0U};
    std::size_t evictable_pages{0U};
    std::size_t prefix_hit_tokens{0U};
    std::size_t branch_count{0U};
    std::size_t max_depth{0U};
    std::size_t active_branches{0U};
};

class PrefixRadixTree final {
public:
    static constexpr std::uint32_t kInvalidNode = std::numeric_limits<std::uint32_t>::max();

    PrefixRadixTree(PagePool& pool, std::size_t max_nodes);
    ~PrefixRadixTree();
    PrefixRadixTree(const PrefixRadixTree&) = delete;
    PrefixRadixTree& operator=(const PrefixRadixTree&) = delete;
    PrefixRadixTree(PrefixRadixTree&&) = delete;
    PrefixRadixTree& operator=(PrefixRadixTree&&) = delete;

    // A lookup refreshes the LRU and counts matched tokens once, including partial hits.
    [[nodiscard]] MatchResult match_prefix(std::span<const std::uint32_t> tokens) const noexcept;
    // Reports the full match even when only the first capacity entries fit.
    [[nodiscard]] MatchResult collect_match_pages(std::span<const std::uint32_t> tokens,
                                                   PageId* page_ids,
                                                   std::size_t* page_lengths,
                                                   std::size_t capacity) const noexcept;

    bool insert(std::span<const std::uint32_t> tokens) noexcept;
    bool insert_from_pages(std::span<const std::uint32_t> tokens,
                           std::span<const PageId> source_pages,
                           std::span<const std::size_t> source_lengths) noexcept;

    [[nodiscard]] std::size_t node_count() const noexcept { return used_nodes_; }
    [[nodiscard]] std::size_t page_count() const noexcept { return used_pages_; }
    [[nodiscard]] TreeAudit audit_invariants() const noexcept;
    [[nodiscard]] bool verify_invariants() const noexcept;
    [[nodiscard]] TreeStats stats() const noexcept;
    [[nodiscard]] std::string export_dot() const;

    std::size_t evict_cold(std::size_t limit) noexcept;
    // Fails without mutation while a page is pinned or active.
    bool reset() noexcept;
    bool pin_page(PageId page) noexcept { return pool_.pin(page); }
    bool unpin_page(PageId page) noexcept { return pool_.unpin(page); }
    void touch_page(PageId page) noexcept { pool_.touch(page); }
    [[nodiscard]] PageId page_for_prefix(std::span<const std::uint32_t> prefix,
                                         std::size_t page_index) const noexcept;

    [[nodiscard]] std::size_t prefix_hit_tokens() const noexcept { return prefix_hit_tokens_; }

private:
    friend class SpecSession;
    struct Node {
        bool used{false};
        std::uint32_t token{0U};
        std::uint32_t parent{kInvalidNode};
        std::uint32_t first_child{kInvalidNode};
        std::uint32_t next_sibling{kInvalidNode};
        std::uint32_t depth{0U};
        PageId page{kInvalidPage};
    };

    [[nodiscard]] std::uint32_t find_child(std::uint32_t parent, std::uint32_t token) const noexcept;
    std::uint32_t add_child(std::uint32_t parent, std::uint32_t token) noexcept;
    [[nodiscard]] std::uint32_t longest(std::span<const std::uint32_t> tokens) const noexcept;
    [[nodiscard]] PageId backing_page(std::uint32_t node) const noexcept;
    bool insert_path(std::span<const std::uint32_t> tokens,
                     std::span<const PageId> sources) noexcept;
    [[nodiscard]] static bool eviction_thunk(PageId page, void* context) noexcept;
    bool evict_page(PageId page) noexcept;
    void prune(std::uint32_t node) noexcept;

    PagePool& pool_;
    std::size_t max_nodes_{0U};
    std::unique_ptr<Node[]> nodes_{};
    std::unique_ptr<std::uint32_t[]> page_nodes_{};
    std::unique_ptr<std::size_t[]> audit_refs_{};
    SpecSession* sessions_{nullptr};
    std::uint32_t free_node_{kInvalidNode};
    std::size_t used_nodes_{0U};
    std::size_t used_pages_{0U};
    mutable std::size_t prefix_hit_tokens_{0U};
};

using RadixTree = PrefixRadixTree;

}  // namespace spec_kv
