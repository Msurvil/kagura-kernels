#include "prefill_chunked_kv_allocator/allocator.hpp"

#include <cassert>
#include <new>

namespace prefill_chunked_kv_allocator {

std::size_t ChunkedKVAllocator::next_power_of_two(std::size_t value) {
    if (value < 2) return 2;
    std::size_t result = 1;
    while (result < value) {
        if (result > (std::numeric_limits<std::size_t>::max() / 2)) {
            throw std::invalid_argument("table capacity overflow");
        }
        result <<= 1;
    }
    return result;
}

std::uint64_t ChunkedKVAllocator::integer_hash(std::uint64_t value) noexcept {
    value ^= value >> 30;
    value *= 0xbf58476d1ce4e5b9ULL;
    value ^= value >> 27;
    value *= 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

std::uint64_t ChunkedKVAllocator::mix_hash(std::uint64_t value) noexcept {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

std::uint64_t ChunkedKVAllocator::chain_hash(std::uint64_t previous,
                                             std::span<const std::uint64_t> tokens) noexcept {
    std::uint64_t value = previous;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        value = mix_hash(value ^ mix_hash(tokens[i] + 0x517cc1b727220a95ULL +
                                          static_cast<std::uint64_t>(i)));
    }
    return mix_hash(value ^ static_cast<std::uint64_t>(tokens.size()));
}

ChunkedKVAllocator::ChunkedKVAllocator(const Config& config) : config_(config) {
    if (config.page_size == 0 || config.total_pages == 0 || config.max_sequences == 0 ||
        config.max_context_tokens == 0) {
        throw std::invalid_argument("page size, page count, sequence count, and context must be nonzero");
    }
    if (config.max_context_tokens > std::numeric_limits<std::size_t>::max() - config.page_size + 1) {
        throw std::invalid_argument("context size overflow");
    }
    page_size_ = config.page_size;
    total_pages_ = config.total_pages;
    max_sequences_ = config.max_sequences;
    max_context_tokens_ = config.max_context_tokens;
    max_pages_per_sequence_ = (max_context_tokens_ + page_size_ - 1) / page_size_;
    if (config.hash_table_capacity == 0 && total_pages_ > (std::numeric_limits<std::size_t>::max() - 1) / 4) {
        throw std::invalid_argument("hash table size overflow");
    }
    if (config.sequence_table_capacity == 0 && max_sequences_ > (std::numeric_limits<std::size_t>::max() - 1) / 4) {
        throw std::invalid_argument("sequence table size overflow");
    }
    if (total_pages_ > std::numeric_limits<std::size_t>::max() / 2 ||
        max_sequences_ > std::numeric_limits<std::size_t>::max() / 2) {
        throw std::invalid_argument("table size overflow");
    }
    hash_table_capacity_ = next_power_of_two(config.hash_table_capacity == 0
                                                  ? total_pages_ * 4 + 1
                                                  : config.hash_table_capacity);
    sequence_table_capacity_ = next_power_of_two(config.sequence_table_capacity == 0
                                                      ? max_sequences_ * 4 + 1
                                                      : config.sequence_table_capacity);
    if (total_pages_ > static_cast<std::size_t>(std::numeric_limits<PageId>::max())) {
        throw std::invalid_argument("page count exceeds PageId range");
    }
    if (max_sequences_ > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::invalid_argument("sequence count exceeds slot range");
    }
    if (hash_table_capacity_ < total_pages_ * 2 || sequence_table_capacity_ < max_sequences_ * 2) {
        throw std::invalid_argument("hash tables must provide at least two slots per object");
    }
    if (page_size_ > std::numeric_limits<std::size_t>::max() / total_pages_ ||
        max_pages_per_sequence_ > std::numeric_limits<std::size_t>::max() / max_sequences_) {
        throw std::invalid_argument("storage size overflow");
    }

    pages_ = std::make_unique<PageMeta[]>(total_pages_);
    page_tokens_ = std::make_unique<std::uint64_t[]>(total_pages_ * page_size_);
    free_stack_ = std::make_unique<PageId[]>(total_pages_);
    sequences_ = std::make_unique<SequenceSlot[]>(max_sequences_);
    sequence_pages_ = std::make_unique<PageId[]>(max_sequences_ * max_pages_per_sequence_);
    free_sequence_stack_ = std::make_unique<std::uint32_t[]>(max_sequences_);
    sequence_table_ = std::make_unique<SequenceEntry[]>(sequence_table_capacity_);
    hash_table_ = std::make_unique<HashEntry[]>(hash_table_capacity_);
    plan_ = std::make_unique<PlanEntry[]>(max_pages_per_sequence_);
    newly_allocated_scratch_ = std::make_unique<PageId[]>(max_pages_per_sequence_);

    free_top_ = total_pages_;
    for (std::size_t i = 0; i < total_pages_; ++i) {
        if (i > std::numeric_limits<PageId>::max()) throw std::invalid_argument("too many pages");
        free_stack_[i] = static_cast<PageId>(total_pages_ - 1 - i);
    }
    free_sequence_top_ = max_sequences_;
    for (std::size_t i = 0; i < max_sequences_; ++i) {
        if (i > std::numeric_limits<std::uint32_t>::max()) throw std::invalid_argument("too many sequences");
        free_sequence_stack_[i] = static_cast<std::uint32_t>(max_sequences_ - 1 - i);
    }
}

std::size_t ChunkedKVAllocator::find_sequence_entry(SequenceId sequence_id) const noexcept {
    const std::size_t mask = sequence_table_capacity_ - 1;
    const std::size_t start = static_cast<std::size_t>(integer_hash(sequence_id) & mask);
    for (std::size_t step = 0; step < sequence_table_capacity_; ++step) {
        const SequenceEntry& entry = sequence_table_[(start + step) & mask];
        if (entry.state == table_empty) return std::numeric_limits<std::size_t>::max();
        if (entry.state == table_full && entry.id == sequence_id) return (start + step) & mask;
    }
    return std::numeric_limits<std::size_t>::max();
}

std::size_t ChunkedKVAllocator::find_sequence_insertion(SequenceId sequence_id) const noexcept {
    const std::size_t mask = sequence_table_capacity_ - 1;
    const std::size_t start = static_cast<std::size_t>(integer_hash(sequence_id) & mask);
    std::size_t tombstone = std::numeric_limits<std::size_t>::max();
    for (std::size_t step = 0; step < sequence_table_capacity_; ++step) {
        const std::size_t index = (start + step) & mask;
        const SequenceEntry& entry = sequence_table_[index];
        if (entry.state == table_full && entry.id == sequence_id) return index;
        if (entry.state == table_tombstone && tombstone == std::numeric_limits<std::size_t>::max()) tombstone = index;
        if (entry.state == table_empty) return tombstone == std::numeric_limits<std::size_t>::max() ? index : tombstone;
    }
    return tombstone;
}

std::size_t ChunkedKVAllocator::allocate_sequence_slot() noexcept {
    if (free_sequence_top_ == 0) return std::numeric_limits<std::size_t>::max();
    return free_sequence_stack_[--free_sequence_top_];
}

void ChunkedKVAllocator::release_sequence_slot(std::size_t slot) noexcept {
    sequences_[slot] = SequenceSlot{};
    free_sequence_stack_[free_sequence_top_++] = static_cast<std::uint32_t>(slot);
}

ChunkedKVAllocator::SequenceSlot* ChunkedKVAllocator::lookup_sequence(SequenceId sequence_id) noexcept {
    const std::size_t entry_index = find_sequence_entry(sequence_id);
    if (entry_index == std::numeric_limits<std::size_t>::max()) return nullptr;
    return &sequences_[sequence_table_[entry_index].slot];
}

const ChunkedKVAllocator::SequenceSlot* ChunkedKVAllocator::lookup_sequence(SequenceId sequence_id) const noexcept {
    const std::size_t entry_index = find_sequence_entry(sequence_id);
    if (entry_index == std::numeric_limits<std::size_t>::max()) return nullptr;
    return &sequences_[sequence_table_[entry_index].slot];
}

ChunkedKVAllocator::ReserveResult ChunkedKVAllocator::reserve_chunk(SequenceId sequence_id,
                                                                    std::size_t chunk_len) noexcept {
    ReserveResult result;
    result.chunk_len = chunk_len;
    SequenceSlot* sequence = lookup_sequence(sequence_id);
    if (sequence == nullptr && chunk_len > max_context_tokens_) {
        result.error = Error::context_exceeded;
        return result;
    }
    if (sequence == nullptr) {
        const std::size_t slot = allocate_sequence_slot();
        if (slot == std::numeric_limits<std::size_t>::max()) {
            result.error = Error::sequence_table_full;
            return result;
        }
        const std::size_t entry_index = find_sequence_insertion(sequence_id);
        if (entry_index == std::numeric_limits<std::size_t>::max()) {
            free_sequence_stack_[free_sequence_top_++] = static_cast<std::uint32_t>(slot);
            result.error = Error::sequence_table_full;
            return result;
        }
        SequenceEntry& entry = sequence_table_[entry_index];
        entry.id = sequence_id;
        entry.slot = static_cast<std::uint32_t>(slot);
        entry.state = table_full;
        sequence = &sequences_[slot];
        sequence->id = sequence_id;
        sequence->used = true;
        ++active_sequences_;
    }
    if (sequence->reserved) {
        result.error = Error::sequence_already_reserved;
        return result;
    }
    if (chunk_len > max_context_tokens_ - sequence->committed_tokens) {
        result.error = Error::context_exceeded;
        return result;
    }
    const std::size_t old_pages = sequence->page_count;
    const std::size_t new_pages = (sequence->committed_tokens + chunk_len + page_size_ - 1) / page_size_;
    result.worst_case_new_pages = new_pages >= old_pages ? new_pages - old_pages : 0;
    sequence->pending_len = chunk_len;
    sequence->reserved = true;
    return result;
}

ChunkedKVAllocator::CommitResult ChunkedKVAllocator::commit_chunk(
    SequenceId sequence_id, std::span<const std::uint64_t> tokens) noexcept {
    return commit_chunk_generic(sequence_id, tokens.data(), tokens.size());
}

ChunkedKVAllocator::CommitResult ChunkedKVAllocator::commit_chunk(
    SequenceId sequence_id, std::span<const std::uint32_t> tokens) noexcept {
    return commit_chunk_generic(sequence_id, tokens.data(), tokens.size());
}

ChunkedKVAllocator::CommitResult ChunkedKVAllocator::commit_chunk(
    SequenceId sequence_id, std::span<const std::int32_t> tokens) noexcept {
    return commit_chunk_generic(sequence_id, tokens.data(), tokens.size());
}

ChunkedKVAllocator::Error ChunkedKVAllocator::release_sequence(SequenceId sequence_id) noexcept {
    const std::size_t entry_index = find_sequence_entry(sequence_id);
    if (entry_index == std::numeric_limits<std::size_t>::max()) return Error::invalid_sequence;
    const std::size_t slot = sequence_table_[entry_index].slot;
    SequenceSlot& sequence = sequences_[slot];
    const std::size_t base = slot * max_pages_per_sequence_;
    for (std::size_t i = 0; i < sequence.page_count; ++i) {
        const PageId page = sequence_pages_[base + i];
        if (page != invalid_page) {
            release_page(page, pages_[page].cacheable);
            sequence_pages_[base + i] = invalid_page;
        }
    }
    sequence_table_[entry_index].state = table_tombstone;
    release_sequence_slot(slot);
    --active_sequences_;
    return Error::ok;
}

bool ChunkedKVAllocator::contains_sequence(SequenceId sequence_id) const noexcept {
    return lookup_sequence(sequence_id) != nullptr;
}

std::size_t ChunkedKVAllocator::sequence_tokens(SequenceId sequence_id) const noexcept {
    const SequenceSlot* sequence = lookup_sequence(sequence_id);
    return sequence == nullptr ? 0 : sequence->committed_tokens;
}

std::size_t ChunkedKVAllocator::sequence_pages(SequenceId sequence_id) const noexcept {
    const SequenceSlot* sequence = lookup_sequence(sequence_id);
    return sequence == nullptr ? 0 : sequence->page_count;
}

ChunkedKVAllocator::Stats ChunkedKVAllocator::stats() const noexcept {
    Stats result;
    result.total_pages = total_pages_;
    result.free_pages = free_top_;
    result.pinned_pages = total_pages_ - free_top_ - cached_count_;
    result.cached_evictable_pages = cached_count_;
    result.active_sequences = active_sequences_;
    for (std::size_t i = 0; i < max_sequences_; ++i) {
        if (sequences_[i].used) result.committed_tokens += sequences_[i].committed_tokens;
    }
    return result;
}

ChunkedKVAllocator::InvariantReport ChunkedKVAllocator::check_invariants() const noexcept {
    InvariantReport report;
    report.total = total_pages_;
    for (std::size_t i = 0; i < total_pages_; ++i) {
        if (pages_[i].state == PageState::free) ++report.free;
        else if (pages_[i].state == PageState::cached) ++report.cached_evictable;
        else if (pages_[i].state == PageState::pinned) ++report.pinned;
        else return report;
        if (pages_[i].state == PageState::free && pages_[i].refcount != 0) return report;
        if (pages_[i].state == PageState::cached && pages_[i].refcount != 0) return report;
        if (pages_[i].state == PageState::pinned && pages_[i].refcount == 0) return report;
    }
    std::size_t lru_count = 0;
    PageId previous = invalid_page;
    for (PageId page = lru_head_; page != invalid_page; page = pages_[page].lru_next) {
        if (page >= total_pages_ || pages_[page].state != PageState::cached || pages_[page].lru_prev != previous) return report;
        previous = page;
        ++lru_count;
        if (lru_count > total_pages_) return report;
    }
    if (lru_count != report.cached_evictable || lru_count != cached_count_) return report;
    if ((report.pinned + report.cached_evictable + report.free) != report.total) return report;
    if (free_top_ > total_pages_ || free_top_ != report.free) return report;
    for (std::size_t i = 0; i < free_top_; ++i) {
        const PageId page = free_stack_[i];
        if (page >= total_pages_ || pages_[page].state != PageState::free) return report;
        for (std::size_t j = 0; j < i; ++j) if (free_stack_[j] == page) return report;
    }
    report.ok = true;
    return report;
}

void ChunkedKVAllocator::lru_insert(PageId page) noexcept {
    PageMeta& meta = pages_[page];
    meta.state = PageState::cached;
    meta.lru_prev = invalid_page;
    meta.lru_next = lru_head_;
    if (lru_head_ != invalid_page) pages_[lru_head_].lru_prev = page;
    else lru_tail_ = page;
    lru_head_ = page;
    ++cached_count_;
}

void ChunkedKVAllocator::lru_remove(PageId page) noexcept {
    PageMeta& meta = pages_[page];
    if (meta.lru_prev != invalid_page) pages_[meta.lru_prev].lru_next = meta.lru_next;
    else lru_head_ = meta.lru_next;
    if (meta.lru_next != invalid_page) pages_[meta.lru_next].lru_prev = meta.lru_prev;
    else lru_tail_ = meta.lru_prev;
    meta.lru_prev = invalid_page;
    meta.lru_next = invalid_page;
    if (cached_count_ > 0) --cached_count_;
}

bool ChunkedKVAllocator::evict_one_cached() noexcept {
    if (lru_tail_ == invalid_page) return false;
    const PageId page = lru_tail_;
    lru_remove(page);
    free_page(page);
    return true;
}

bool ChunkedKVAllocator::ensure_free_pages(std::size_t count) noexcept {
    while (free_top_ < count) {
        if (!evict_one_cached()) return false;
    }
    return true;
}

ChunkedKVAllocator::PageId ChunkedKVAllocator::allocate_page() noexcept {
    if (free_top_ == 0 && !evict_one_cached()) return invalid_page;
    if (free_top_ == 0) return invalid_page;
    const PageId page = free_stack_[--free_top_];
    PageMeta& meta = pages_[page];
    meta.hash = 0;
    meta.refcount = 1;
    meta.lru_prev = invalid_page;
    meta.lru_next = invalid_page;
    meta.state = PageState::pinned;
    meta.indexed = false;
    meta.cacheable = false;
    return page;
}

void ChunkedKVAllocator::free_page(PageId page) noexcept {
    PageMeta& meta = pages_[page];
    if (meta.indexed) {
        remove_hash_page(meta.hash, page);
        meta.indexed = false;
    }
    meta.hash = 0;
    meta.refcount = 0;
    meta.cacheable = false;
    meta.state = PageState::free;
    meta.lru_prev = invalid_page;
    meta.lru_next = invalid_page;
    free_stack_[free_top_++] = page;
}

void ChunkedKVAllocator::retain_page(PageId page) noexcept {
    PageMeta& meta = pages_[page];
    if (meta.state == PageState::cached) lru_remove(page);
    meta.state = PageState::pinned;
    ++meta.refcount;
}

void ChunkedKVAllocator::release_page(PageId page, bool cacheable) noexcept {
    PageMeta& meta = pages_[page];
    assert(meta.refcount > 0);
    --meta.refcount;
    if (meta.refcount != 0) return;
    if (cacheable && meta.indexed) {
        lru_insert(page);
    } else {
        free_page(page);
    }
}

ChunkedKVAllocator::PageId ChunkedKVAllocator::find_hash_page(std::uint64_t hash) const noexcept {
    const std::size_t mask = hash_table_capacity_ - 1;
    const std::size_t start = static_cast<std::size_t>(integer_hash(hash) & mask);
    for (std::size_t step = 0; step < hash_table_capacity_; ++step) {
        const HashEntry& entry = hash_table_[(start + step) & mask];
        if (entry.state == table_empty) return invalid_page;
        if (entry.state == table_full && entry.hash == hash) return entry.page;
    }
    return invalid_page;
}

bool ChunkedKVAllocator::insert_hash_page(std::uint64_t hash, PageId page) noexcept {
    const std::size_t mask = hash_table_capacity_ - 1;
    const std::size_t start = static_cast<std::size_t>(integer_hash(hash) & mask);
    std::size_t tombstone = std::numeric_limits<std::size_t>::max();
    for (std::size_t step = 0; step < hash_table_capacity_; ++step) {
        const std::size_t index = (start + step) & mask;
        HashEntry& entry = hash_table_[index];
        if (entry.state == table_full && entry.hash == hash) {
            entry.page = page;
            return true;
        }
        if (entry.state == table_tombstone && tombstone == std::numeric_limits<std::size_t>::max()) tombstone = index;
        if (entry.state == table_empty) {
            const std::size_t target = tombstone == std::numeric_limits<std::size_t>::max() ? index : tombstone;
            hash_table_[target].hash = hash;
            hash_table_[target].page = page;
            hash_table_[target].state = table_full;
            return true;
        }
    }
    if (tombstone != std::numeric_limits<std::size_t>::max()) {
        hash_table_[tombstone].hash = hash;
        hash_table_[tombstone].page = page;
        hash_table_[tombstone].state = table_full;
        return true;
    }
    return false;
}

void ChunkedKVAllocator::remove_hash_page(std::uint64_t hash, PageId page) noexcept {
    const std::size_t mask = hash_table_capacity_ - 1;
    const std::size_t start = static_cast<std::size_t>(integer_hash(hash) & mask);
    for (std::size_t step = 0; step < hash_table_capacity_; ++step) {
        HashEntry& entry = hash_table_[(start + step) & mask];
        if (entry.state == table_empty) return;
        if (entry.state == table_full && entry.hash == hash && entry.page == page) {
            entry.state = table_tombstone;
            entry.page = invalid_page;
            return;
        }
    }
}

} // namespace prefill_chunked_kv_allocator
