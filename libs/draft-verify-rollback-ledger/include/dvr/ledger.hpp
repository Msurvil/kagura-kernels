#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <variant>

namespace dvr {

using PageId = std::size_t;
using KvHandle = std::uint64_t;
using ExpertId = std::size_t;
inline constexpr PageId no_page = (std::numeric_limits<PageId>::max)();

struct ExpertStats {
    std::uint64_t frequency{};
    std::uint64_t last_used{};

    bool operator==(const ExpertStats&) const = default;
};

struct KvPageAlloc {
    PageId page;
};

struct RingOverwrite {
    std::size_t slot;
    KvHandle previous;
};

struct CacheTouch {
    ExpertId expert;
    ExpertStats previous;
};

struct PosAdvance {
    std::uint64_t seq_len;
    std::uint64_t touch_count;
};

using UndoEntry = std::variant<PosAdvance, KvPageAlloc, RingOverwrite, CacheTouch>;

// Supply disjoint buffers for the ledger's exclusive use throughout its lifetime.
struct Storage {
    std::span<PageId> page_table;
    std::span<PageId> free_pages;
    std::span<KvHandle> draft_window;
    std::span<ExpertStats> experts;
    std::span<UndoEntry> undo_log;
};

struct TargetView {
    std::uint64_t seq_len;
    std::span<const PageId> pages;
    std::span<const PageId> free_pages;
};

struct DraftView {
    std::uint64_t seq_len;
    std::span<const KvHandle> window;
    std::size_t next_slot;
};

struct CacheView {
    std::uint64_t touch_count;
    std::span<const ExpertStats> experts;
};

struct StateView {
    TargetView target;
    DraftView draft;
    CacheView cache;
};

enum class Status {
    ok,
    invalid_storage,
    round_active,
    no_active_round,
    invalid_accepted_count,
    invalid_expert,
    out_of_pages,
    log_full,
    counter_overflow
};

// Single writer. A view borrows live storage, including any tentative steps.
class SpecTransactionLedger final {
public:
    explicit SpecTransactionLedger(Storage storage, std::size_t tokens_per_page) noexcept;
    ~SpecTransactionLedger() noexcept;
    SpecTransactionLedger(const SpecTransactionLedger&) = delete;
    SpecTransactionLedger& operator=(const SpecTransactionLedger&) = delete;
    SpecTransactionLedger(SpecTransactionLedger&&) = delete;
    SpecTransactionLedger& operator=(SpecTransactionLedger&&) = delete;

    [[nodiscard]] Status begin_round(std::uint64_t round_id) noexcept;
    // Each occurrence of an expert ID is one touch, in routing order.
    [[nodiscard]] Status append_step(KvHandle kv, std::span<const ExpertId> experts) noexcept;
    [[nodiscard]] Status commit(std::size_t accepted_count) noexcept;
    void abort_all() noexcept;

    [[nodiscard]] StateView state() const noexcept;
    [[nodiscard]] std::optional<std::uint64_t> active_round() const noexcept { return round_; }
    [[nodiscard]] std::size_t step_count() const noexcept { return steps_; }
    [[nodiscard]] std::size_t log_size() const noexcept { return used_; }

private:
    void push(const UndoEntry& entry) noexcept;
    void finish(std::size_t keep) noexcept;
    void undo(PosAdvance entry) noexcept;
    void undo(KvPageAlloc entry) noexcept;
    void undo(RingOverwrite entry) noexcept;
    void undo(CacheTouch entry) noexcept;

    Storage storage_;
    std::size_t tokens_per_page_;
    std::uint64_t seq_len_{};
    std::uint64_t touches_{};
    std::size_t page_count_{};
    std::size_t next_slot_{};

    std::optional<std::uint64_t> round_;
    std::optional<std::size_t> last_commit_;
    std::size_t steps_{};
    std::size_t next_entry_{};
    std::size_t used_{};
};

} // namespace dvr
