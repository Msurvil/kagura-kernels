#pragma once

#include "spec_kv/radix_tree.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>

namespace spec_kv {

struct SessionAudit {
    bool ok{false};
    std::size_t token_count{0U};
    std::size_t page_count{0U};
};

class SpecSession final {
public:
    static constexpr std::size_t kFailure = std::numeric_limits<std::size_t>::max();

    SpecSession(PagePool& pool, PrefixRadixTree& tree, std::size_t max_tokens);
    ~SpecSession();
    SpecSession(const SpecSession&) = delete;
    SpecSession& operator=(const SpecSession&) = delete;
    SpecSession(SpecSession&&) = delete;
    SpecSession& operator=(SpecSession&&) = delete;

    [[nodiscard]] std::size_t attach_prefix(std::span<const std::uint32_t> requested) noexcept;
    // An inactive destination shares confirmed pages with a live source.
    bool fork_from(const SpecSession& source) noexcept;
    // Keep a confirmed winner, clearing all other distinct branches in the span.
    static bool collapse(std::span<SpecSession* const> branches, std::size_t winner) noexcept;
    bool append_confirmed(std::span<const std::uint32_t> tokens) noexcept;
    bool begin_spec_step(std::span<const std::uint32_t> draft_tokens) noexcept;
    bool commit_spec_step(std::size_t accepted_count,
                          std::optional<std::uint32_t> bonus_token = std::nullopt) noexcept;
    bool rollback_to(std::size_t token_count) noexcept;
    bool park_to_tree() noexcept;
    void clear() noexcept;

    [[nodiscard]] bool active() const noexcept { return active_; }
    [[nodiscard]] std::size_t draft_count() const noexcept { return draft_count_; }
    [[nodiscard]] std::size_t token_count() const noexcept { return token_count_; }
    [[nodiscard]] std::span<const std::uint32_t> logical_tokens() const noexcept;
    [[nodiscard]] std::size_t page_count() const noexcept { return page_count_; }
    [[nodiscard]] PageId physical_page_at(std::size_t index) const noexcept;
    [[nodiscard]] std::size_t page_tokens_at(std::size_t index) const noexcept;
    [[nodiscard]] SessionAudit audit_invariants() const noexcept;

private:
    friend class PrefixRadixTree;
    void finish_draft(bool restore) noexcept;
    [[nodiscard]] std::size_t pages_needed_for_append(std::size_t count) const noexcept;
    bool append_one(std::uint32_t token) noexcept;
    bool ensure_writable_tail() noexcept;
    bool truncate(std::size_t token_count) noexcept;

    PagePool& pool_;
    PrefixRadixTree& tree_;
    std::size_t max_tokens_{0U};
    std::size_t max_pages_{0U};
    std::unique_ptr<std::uint32_t[]> tokens_{};
    std::unique_ptr<PageId[]> pages_{};
    std::unique_ptr<std::size_t[]> page_lengths_{};
    std::size_t token_count_{0U};
    std::size_t page_count_{0U};
    std::size_t draft_base_{0U};
    std::size_t draft_count_{0U};
    PageId saved_tail_{kInvalidPage};
    SpecSession* next_{nullptr};
    bool active_{false};
};

}  // namespace spec_kv
