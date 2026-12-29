#include <dvr/ledger.hpp>

#include <algorithm>
#include <numeric>
#include <type_traits>

namespace dvr {

static_assert(std::is_trivially_copyable_v<UndoEntry>);

SpecTransactionLedger::SpecTransactionLedger(Storage storage, std::size_t tokens_per_page) noexcept
    : storage_(storage), tokens_per_page_(tokens_per_page) {
    if (tokens_per_page == 0 || storage.draft_window.empty() ||
        storage.page_table.size() != storage.free_pages.size()) {
        tokens_per_page_ = 0;
        return;
    }
    std::ranges::fill(storage.page_table, no_page);
    std::iota(storage.free_pages.begin(), storage.free_pages.end(), PageId{0});
    std::ranges::fill(storage.draft_window, KvHandle{0});
    std::ranges::fill(storage.experts, ExpertStats{});
}

SpecTransactionLedger::~SpecTransactionLedger() noexcept {
    abort_all();
}

StateView SpecTransactionLedger::state() const noexcept {
    if (tokens_per_page_ == 0) {
        return {};
    }
    // One position is shared by both views so the two lengths cannot diverge.
    return {{seq_len_, storage_.page_table.first(page_count_),
             storage_.free_pages.first(storage_.free_pages.size() - page_count_)},
            {seq_len_, storage_.draft_window, next_slot_},
            {touches_, storage_.experts}};
}

Status SpecTransactionLedger::begin_round(std::uint64_t round_id) noexcept {
    if (tokens_per_page_ == 0) {
        return Status::invalid_storage;
    }
    if (round_) {
        return Status::round_active;
    }
    round_ = round_id;
    last_commit_.reset();
    return Status::ok;
}

void SpecTransactionLedger::push(const UndoEntry& entry) noexcept {
    storage_.undo_log[next_entry_] = entry;
    if (++next_entry_ == storage_.undo_log.size()) {
        next_entry_ = 0;
    }
    ++used_;
}

Status SpecTransactionLedger::append_step(KvHandle kv, std::span<const ExpertId> experts) noexcept {
    if (!round_) {
        return Status::no_active_round;
    }
    const bool needs_page = seq_len_ % tokens_per_page_ == 0;
    if (needs_page && page_count_ == storage_.page_table.size()) {
        return Status::out_of_pages;
    }
    // Reserve the entire step before writing even its first record.
    const std::size_t fixed = needs_page ? 3 : 2;
    const std::size_t room = storage_.undo_log.size() - used_;
    if (room < fixed || experts.size() > room - fixed) {
        return Status::log_full;
    }
    constexpr auto limit = (std::numeric_limits<std::uint64_t>::max)();
    if (seq_len_ == limit || experts.size() > limit - touches_) {
        return Status::counter_overflow;
    }
    for (const auto id : experts) {
        if (id >= storage_.experts.size()) {
            return Status::invalid_expert;
        }
    }

    // The first entry is also the step boundary when walking backward.
    push(PosAdvance{seq_len_, touches_});
    for (const auto id : experts) {
        auto& stats = storage_.experts[id];
        push(CacheTouch{id, stats});
        ++stats.frequency;
        stats.last_used = ++touches_;
    }
    if (needs_page) {
        auto& page = storage_.free_pages[storage_.free_pages.size() - 1 - page_count_];
        push(KvPageAlloc{page});
        storage_.page_table[page_count_++] = page;
        page = no_page;
    }
    auto& slot = storage_.draft_window[next_slot_];
    push(RingOverwrite{next_slot_, slot});
    slot = kv;
    if (++next_slot_ == storage_.draft_window.size()) {
        next_slot_ = 0;
    }
    ++seq_len_;
    ++steps_;
    return Status::ok;
}

void SpecTransactionLedger::undo(RingOverwrite entry) noexcept {
    next_slot_ = entry.slot;
    storage_.draft_window[next_slot_] = entry.previous;
}

void SpecTransactionLedger::undo(KvPageAlloc entry) noexcept {
    storage_.page_table[--page_count_] = no_page;
    storage_.free_pages[storage_.free_pages.size() - 1 - page_count_] = entry.page;
}

void SpecTransactionLedger::undo(CacheTouch entry) noexcept {
    storage_.experts[entry.expert] = entry.previous;
}

void SpecTransactionLedger::undo(PosAdvance entry) noexcept {
    seq_len_ = entry.seq_len;
    touches_ = entry.touch_count;
    --steps_;
}

void SpecTransactionLedger::finish(std::size_t keep) noexcept {
    while (steps_ > keep) {
        if (next_entry_ == 0) {
            next_entry_ = storage_.undo_log.size();
        }
        const auto& entry = storage_.undo_log[--next_entry_];
        --used_;
        std::visit([this](auto record) noexcept { undo(record); }, entry);
    }
    // Discard the accepted prefix in constant time, retaining the circular cursor.
    used_ = 0;
    steps_ = 0;
    round_.reset();
}

Status SpecTransactionLedger::commit(std::size_t accepted_count) noexcept {
    if (!round_) {
        return last_commit_ == accepted_count ? Status::ok : Status::no_active_round;
    }
    if (accepted_count > steps_) {
        return Status::invalid_accepted_count;
    }
    finish(accepted_count);
    last_commit_ = accepted_count;
    return Status::ok;
}

void SpecTransactionLedger::abort_all() noexcept {
    if (round_) {
        finish(0);
    }
}

} // namespace dvr
