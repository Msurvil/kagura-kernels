#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace prefill_chunked_kv_allocator {

class ChunkedKVAllocator {
public:
    using SequenceId = std::uint64_t;
    using PageId = std::uint32_t;
    static constexpr PageId invalid_page = std::numeric_limits<PageId>::max();

    enum class Error : std::uint8_t {
        ok = 0,
        invalid_configuration,
        invalid_sequence,
        sequence_table_full,
        sequence_already_reserved,
        no_reservation,
        length_mismatch,
        context_exceeded,
        out_of_pages,
        hash_table_full,
        invalid_tokens
    };

    struct Config {
        std::size_t page_size = 16;
        std::size_t total_pages = 4096;
        std::size_t max_sequences = 1024;
        std::size_t max_context_tokens = 131072;
        std::size_t hash_table_capacity = 0;
        std::size_t sequence_table_capacity = 0;
    };

    struct ReserveResult {
        Error error = Error::ok;
        std::size_t chunk_len = 0;
        std::size_t worst_case_new_pages = 0;
        constexpr explicit operator bool() const noexcept { return error == Error::ok; }
    };

    struct CommitResult {
        Error error = Error::ok;
        std::size_t reused_tokens = 0;
        std::span<const PageId> newly_allocated_pages{};
        constexpr explicit operator bool() const noexcept { return error == Error::ok; }
    };

    struct Stats {
        std::size_t total_pages = 0;
        std::size_t free_pages = 0;
        std::size_t pinned_pages = 0;
        std::size_t cached_evictable_pages = 0;
        std::size_t active_sequences = 0;
        std::size_t committed_tokens = 0;
    };

    struct InvariantReport {
        bool ok = false;
        std::size_t pinned = 0;
        std::size_t cached_evictable = 0;
        std::size_t free = 0;
        std::size_t total = 0;
    };

    explicit ChunkedKVAllocator(const Config& config);
    ~ChunkedKVAllocator() = default;
    ChunkedKVAllocator(const ChunkedKVAllocator&) = delete;
    ChunkedKVAllocator& operator=(const ChunkedKVAllocator&) = delete;
    ChunkedKVAllocator(ChunkedKVAllocator&&) noexcept = default;
    ChunkedKVAllocator& operator=(ChunkedKVAllocator&&) noexcept = default;

    ReserveResult reserve_chunk(SequenceId sequence_id, std::size_t chunk_len) noexcept;

    CommitResult commit_chunk(SequenceId sequence_id,
                              std::span<const std::uint64_t> tokens) noexcept;
    CommitResult commit_chunk(SequenceId sequence_id,
                              std::span<const std::uint32_t> tokens) noexcept;
    CommitResult commit_chunk(SequenceId sequence_id,
                              std::span<const std::int32_t> tokens) noexcept;

    template <class Token>
    CommitResult commit_chunk(SequenceId sequence_id,
                              std::span<const Token> tokens) noexcept
        requires(std::is_integral_v<Token> &&
                 !std::is_same_v<std::remove_cv_t<Token>, std::uint64_t> &&
                 !std::is_same_v<std::remove_cv_t<Token>, std::uint32_t> &&
                 !std::is_same_v<std::remove_cv_t<Token>, std::int32_t>)
    {
        return commit_chunk_generic(sequence_id, tokens.data(), tokens.size());
    }

    Error release_sequence(SequenceId sequence_id) noexcept;
    bool contains_sequence(SequenceId sequence_id) const noexcept;
    std::size_t sequence_tokens(SequenceId sequence_id) const noexcept;
    std::size_t sequence_pages(SequenceId sequence_id) const noexcept;

    [[nodiscard]] Stats stats() const noexcept;
    [[nodiscard]] InvariantReport check_invariants() const noexcept;
    [[nodiscard]] bool invariant_holds() const noexcept { return check_invariants().ok; }

    [[nodiscard]] std::size_t page_size() const noexcept { return page_size_; }
    [[nodiscard]] std::size_t total_pages() const noexcept { return total_pages_; }
    [[nodiscard]] std::size_t max_context_tokens() const noexcept { return max_context_tokens_; }
    [[nodiscard]] std::size_t cached_pages() const noexcept { return cached_count_; }
    [[nodiscard]] std::size_t free_pages() const noexcept { return free_top_; }

    static constexpr std::uint64_t initial_hash() noexcept {
        return 0x9e3779b97f4a7c15ULL;
    }

    static std::uint64_t mix_hash(std::uint64_t value) noexcept;
    static std::uint64_t chain_hash(std::uint64_t previous,
                                    std::span<const std::uint64_t> tokens) noexcept;

private:
    enum class PageState : std::uint8_t { free = 0, pinned = 1, cached = 2 };

    struct PageMeta {
        std::uint64_t hash = 0;
        std::uint32_t refcount = 0;
        PageId lru_prev = invalid_page;
        PageId lru_next = invalid_page;
        PageState state = PageState::free;
        bool indexed = false;
        bool cacheable = false;
    };

    struct SequenceSlot {
        SequenceId id = 0;
        std::size_t committed_tokens = 0;
        std::size_t page_count = 0;
        std::uint64_t rolling_hash = initial_hash();
        std::size_t pending_len = 0;
        bool used = false;
        bool reserved = false;
    };

    struct SequenceEntry {
        SequenceId id = 0;
        std::uint32_t slot = 0;
        std::uint8_t state = 0;
    };

    struct HashEntry {
        std::uint64_t hash = 0;
        PageId page = invalid_page;
        std::uint8_t state = 0;
    };

    struct PlanEntry {
        std::size_t page_index = 0;
        std::uint64_t hash = 0;
        PageId existing = invalid_page;
        PageId matched = invalid_page;
        bool has_existing = false;
        bool reuse = false;
    };

    static constexpr std::uint8_t table_empty = 0;
    static constexpr std::uint8_t table_full = 1;
    static constexpr std::uint8_t table_tombstone = 2;

    static std::size_t next_power_of_two(std::size_t value);
    static std::uint64_t integer_hash(std::uint64_t value) noexcept;

    std::size_t find_sequence_entry(SequenceId sequence_id) const noexcept;
    std::size_t find_sequence_insertion(SequenceId sequence_id) const noexcept;
    std::size_t allocate_sequence_slot() noexcept;
    void release_sequence_slot(std::size_t slot) noexcept;
    SequenceSlot* lookup_sequence(SequenceId sequence_id) noexcept;
    const SequenceSlot* lookup_sequence(SequenceId sequence_id) const noexcept;

    PageId find_hash_page(std::uint64_t hash) const noexcept;
    bool insert_hash_page(std::uint64_t hash, PageId page) noexcept;
    void remove_hash_page(std::uint64_t hash, PageId page) noexcept;

    void lru_insert(PageId page) noexcept;
    void lru_remove(PageId page) noexcept;
    bool evict_one_cached() noexcept;
    bool ensure_free_pages(std::size_t count) noexcept;
    PageId allocate_page() noexcept;
    void free_page(PageId page) noexcept;
    void retain_page(PageId page) noexcept;
    void release_page(PageId page, bool cacheable) noexcept;

    template <class Token>
    CommitResult commit_chunk_generic(SequenceId sequence_id,
                                      const Token* tokens,
                                      std::size_t token_count) noexcept;

    template <class Token>
    std::uint64_t token_at(const SequenceSlot& sequence,
                           std::size_t old_tokens,
                           const Token* incoming,
                           std::size_t position) const noexcept;

    template <class Token>
    std::uint64_t block_hash_for(const SequenceSlot& sequence,
                                 std::size_t old_tokens,
                                 const Token* incoming,
                                 std::size_t block_index,
                                 std::uint64_t previous_hash) const noexcept;

    Config config_{};
    std::size_t page_size_ = 0;
    std::size_t total_pages_ = 0;
    std::size_t max_sequences_ = 0;
    std::size_t max_context_tokens_ = 0;
    std::size_t max_pages_per_sequence_ = 0;
    std::size_t free_top_ = 0;
    std::size_t free_sequence_top_ = 0;
    std::size_t cached_count_ = 0;
    std::size_t active_sequences_ = 0;
    PageId lru_head_ = invalid_page;
    PageId lru_tail_ = invalid_page;

    std::unique_ptr<PageMeta[]> pages_;
    std::unique_ptr<std::uint64_t[]> page_tokens_;
    std::unique_ptr<PageId[]> free_stack_;
    std::unique_ptr<SequenceSlot[]> sequences_;
    std::unique_ptr<PageId[]> sequence_pages_;
    std::unique_ptr<std::uint32_t[]> free_sequence_stack_;
    std::unique_ptr<SequenceEntry[]> sequence_table_;
    std::size_t sequence_table_capacity_ = 0;
    std::unique_ptr<HashEntry[]> hash_table_;
    std::size_t hash_table_capacity_ = 0;
    std::unique_ptr<PlanEntry[]> plan_;
    std::unique_ptr<PageId[]> newly_allocated_scratch_;
};

using Allocator = ChunkedKVAllocator;

} // namespace prefill_chunked_kv_allocator

#include "prefill_chunked_kv_allocator/allocator_impl.hpp"
