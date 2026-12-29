#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace spec_kv {

struct Config {
    std::size_t sequence_count;
    std::size_t max_sequence_length;
    std::size_t page_size;
    std::size_t total_pages;
    std::size_t window_size;
    std::size_t max_draft_count;
    std::size_t latent_bytes;
    std::size_t window_bytes;
};

using Bytes = std::span<const std::byte>;

struct TokenView {
    Bytes latent;
    Bytes window;
};

struct Cursor {
    std::size_t seq_len = 0;
    std::size_t ring_head = 0;    // Next physical write slot.
    std::size_t ring_count = 0;
    std::size_t page_cursor = 0;  // Number of mapped pages, including a partial tail.

    bool operator==(const Cursor&) const = default;
};

struct PoolStats {
    std::size_t allocated_pages;
    std::size_t free_pages;
    std::size_t reserved_pages;   // Subset of free pages promised to open transactions.
};

enum class Status {
    ok,
    invalid_sequence,
    invalid_token_size,
    invalid_draft_count,
    invalid_accept_count,
    sequence_full,
    out_of_pages,
    busy,
    destination_not_empty,
    batch_full,
    batch_incomplete,
    inactive
};

class Manager;

// A live handle must not outlive its manager. Dropping it aborts the batch.
class Transaction {
public:
    Transaction(const Transaction&) = delete;
    Transaction& operator=(const Transaction&) = delete;
    Transaction(Transaction&& other) noexcept;
    Transaction& operator=(Transaction&&) = delete;
    ~Transaction();

    [[nodiscard]] Status status() const noexcept { return status_; }
    [[nodiscard]] explicit operator bool() const noexcept { return owner_ != nullptr; }
    [[nodiscard]] Status append_tentative(TokenView token) noexcept;
    // Requires exactly draft_count + 1 tentative rows. Keeps the first accepted_count + 1.
    [[nodiscard]] Status commit_accepted(std::size_t accepted_count) noexcept;
    [[nodiscard]] Status abort() noexcept;

private:
    friend class Manager;
    explicit Transaction(Status error) noexcept : status_(error) {}
    Transaction(Manager& owner, std::size_t id) noexcept : owner_(&owner), id_(id) {}
    void finish(std::size_t keep) noexcept;

    Manager* owner_ = nullptr;
    std::size_t id_ = 0;
    Status status_ = Status::ok;
};

class Manager {
public:
    // Construction validates dimensions and allocates all storage.
    explicit Manager(Config config);
    Manager(const Manager&) = delete;
    Manager& operator=(const Manager&) = delete;
    Manager(Manager&&) = delete;
    Manager& operator=(Manager&&) = delete;

    [[nodiscard]] const Config& config() const noexcept { return config_; }
    [[nodiscard]] Status append(std::size_t seq_id, TokenView token) noexcept;
    [[nodiscard]] Transaction begin_spec_verify(std::size_t seq_id,
                                                std::size_t draft_count) noexcept;
    [[nodiscard]] Status clear(std::size_t seq_id) noexcept;
    // Shares complete immutable pages. The destination must be empty.
    [[nodiscard]] Status fork_sequence(std::size_t source, std::size_t destination) noexcept;

    // Reads include the tentative suffix. Window indices run from oldest to newest.
    [[nodiscard]] std::optional<Cursor> cursor(std::size_t seq_id) const noexcept;
    [[nodiscard]] Bytes latent_at(std::size_t seq_id, std::size_t index) const noexcept;
    [[nodiscard]] Bytes window_at(std::size_t seq_id, std::size_t index) const noexcept;
    [[nodiscard]] std::optional<std::size_t> page_id(std::size_t seq_id,
                                                     std::size_t logical_page) const noexcept;
    [[nodiscard]] std::size_t page_refcount(std::size_t physical_page) const noexcept;
    [[nodiscard]] PoolStats pool_stats() const noexcept;
    // Linear diagnostic scan of sequence mappings, refcounts, reservations and free stack.
    [[nodiscard]] bool check_invariants() noexcept;

private:
    friend class Transaction;
    struct Sequence {
        Cursor current;
        Cursor checkpoint;
        std::size_t batch_size = 0; // Zero when idle.
    };

    [[nodiscard]] std::size_t pages_for(std::size_t length) const noexcept;
    [[nodiscard]] std::size_t available_pages() const noexcept;
    [[nodiscard]] bool valid_sizes(TokenView token) const noexcept;
    [[nodiscard]] std::size_t mapping(std::size_t id, std::size_t logical) const noexcept;
    [[nodiscard]] std::size_t latent_offset(std::size_t id, std::size_t index) const noexcept;
    [[nodiscard]] std::size_t ring_offset(std::size_t id, std::size_t slot) const noexcept;
    [[nodiscard]] std::byte* backup(std::size_t id, std::size_t step) noexcept;
    [[nodiscard]] std::size_t acquire_page() noexcept;
    void release_suffix(std::size_t id, std::size_t retain) noexcept;
    void append_row(std::size_t id, TokenView token) noexcept;
    void finish_batch(std::size_t id, std::size_t keep) noexcept;

    Config config_;
    std::size_t table_stride_;
    std::vector<Sequence> sequences_;
    std::vector<std::size_t> tables_;
    std::vector<std::size_t> refcounts_;
    std::vector<std::size_t> free_stack_;
    std::vector<std::size_t> audit_counts_;
    std::size_t reserved_ = 0;
    std::vector<std::byte> latent_;
    std::vector<std::byte> rings_;
    std::vector<std::byte> undo_;
};

} // namespace spec_kv
