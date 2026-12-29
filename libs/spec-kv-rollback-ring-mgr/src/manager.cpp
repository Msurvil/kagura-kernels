#include "spec_kv/manager.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace spec_kv {
namespace {

std::size_t checked_product(std::size_t a, std::size_t b) {
    if (a > (std::numeric_limits<std::size_t>::max)() / b) {
        throw std::length_error("KV storage dimension overflow");
    }
    return a * b;
}

} // namespace

Manager::Manager(Config config) : config_(config) {
    const auto& c = config_;
    if (!c.sequence_count || !c.page_size || !c.total_pages || !c.window_size ||
        !c.latent_bytes || !c.window_bytes || c.max_draft_count >= c.max_sequence_length) {
        throw std::invalid_argument("Invalid KV dimensions or draft limit");
    }

    table_stride_ = pages_for(c.max_sequence_length);
    const auto table_entries = checked_product(c.sequence_count, table_stride_);
    const auto latent_size = checked_product(checked_product(c.total_pages, c.page_size),
                                             c.latent_bytes);
    const auto ring_size = checked_product(checked_product(c.sequence_count, c.window_size),
                                           c.window_bytes);
    const auto undo_size = checked_product(checked_product(c.sequence_count, c.max_draft_count + 1),
                                           c.window_bytes);

    sequences_.resize(c.sequence_count);
    tables_.resize(table_entries);
    refcounts_.resize(c.total_pages);
    free_stack_.resize(c.total_pages);
    audit_counts_.resize(c.total_pages);
    latent_.resize(latent_size);
    rings_.resize(ring_size);
    undo_.resize(undo_size);
    for (std::size_t i = 0; i < c.total_pages; ++i) {
        free_stack_[i] = c.total_pages - 1 - i;
    }
}

std::size_t Manager::pages_for(std::size_t length) const noexcept {
    return length / config_.page_size + (length % config_.page_size != 0);
}

std::size_t Manager::available_pages() const noexcept {
    return free_stack_.size() - reserved_;
}

bool Manager::valid_sizes(TokenView token) const noexcept {
    return token.latent.size() == config_.latent_bytes && token.window.size() == config_.window_bytes;
}

std::size_t Manager::mapping(std::size_t id, std::size_t logical) const noexcept {
    return tables_[id * table_stride_ + logical];
}

std::size_t Manager::latent_offset(std::size_t id, std::size_t index) const noexcept {
    const auto page = mapping(id, index / config_.page_size);
    return (page * config_.page_size + index % config_.page_size) * config_.latent_bytes;
}

std::size_t Manager::ring_offset(std::size_t id, std::size_t slot) const noexcept {
    return (id * config_.window_size + slot) * config_.window_bytes;
}

std::byte* Manager::backup(std::size_t id, std::size_t step) noexcept {
    return undo_.data() + (id * (config_.max_draft_count + 1) + step) * config_.window_bytes;
}

std::size_t Manager::acquire_page() noexcept {
    assert(!free_stack_.empty());
    const auto page = free_stack_.back();
    free_stack_.pop_back();
    assert(refcounts_[page] == 0);
    refcounts_[page] = 1;
    return page;
}

void Manager::release_suffix(std::size_t id, std::size_t retain) noexcept {
    auto& cursor = sequences_[id].current.page_cursor;
    while (cursor > retain) {
        const auto page = mapping(id, --cursor);
        assert(refcounts_[page] != 0);
        if (--refcounts_[page] == 0) {
            // The stack started full and a page is pushed only on its last release.
            assert(free_stack_.size() < config_.total_pages);
            free_stack_.push_back(page);
        }
    }
}

Status Manager::append(std::size_t id, TokenView token) noexcept {
    if (id >= sequences_.size()) return Status::invalid_sequence;
    const auto& seq = sequences_[id];
    if (seq.batch_size) return Status::busy;
    if (!valid_sizes(token)) return Status::invalid_token_size;
    if (seq.current.seq_len == config_.max_sequence_length) return Status::sequence_full;
    if (seq.current.seq_len % config_.page_size == 0 && available_pages() == 0) {
        return Status::out_of_pages;
    }
    append_row(id, token);
    return Status::ok;
}

Transaction Manager::begin_spec_verify(std::size_t id, std::size_t drafts) noexcept {
    if (id >= sequences_.size()) return Transaction(Status::invalid_sequence);
    auto& seq = sequences_[id];
    if (seq.batch_size) return Transaction(Status::busy);
    if (drafts > config_.max_draft_count) return Transaction(Status::invalid_draft_count);
    const auto batch = drafts + 1;
    if (batch > config_.max_sequence_length - seq.current.seq_len) {
        return Transaction(Status::sequence_full);
    }
    const auto needed = pages_for(seq.current.seq_len + batch) - seq.current.page_cursor;
    if (needed > available_pages()) return Transaction(Status::out_of_pages);

    reserved_ += needed;
    seq.checkpoint = seq.current;
    seq.batch_size = batch;
    return Transaction(*this, id);
}

void Manager::append_row(std::size_t id, TokenView token) noexcept {
    auto& seq = sequences_[id];
    auto& cur = seq.current;
    if (cur.seq_len % config_.page_size == 0) {
        if (seq.batch_size) --reserved_;
        tables_[id * table_stride_ + cur.page_cursor] = acquire_page();
        ++cur.page_cursor;
    }

    auto* ring = rings_.data() + ring_offset(id, cur.ring_head);
    if (seq.batch_size) {
        // A slot may be visited repeatedly. Log its contents before each write.
        std::memcpy(backup(id, cur.seq_len - seq.checkpoint.seq_len), ring, config_.window_bytes);
    }
    std::memcpy(latent_.data() + latent_offset(id, cur.seq_len), token.latent.data(),
                config_.latent_bytes);
    // A caller may be appending a view of the oldest live ring row.
    std::memmove(ring, token.window.data(), config_.window_bytes);
    ++cur.seq_len;
    if (++cur.ring_head == config_.window_size) cur.ring_head = 0;
    if (cur.ring_count < config_.window_size) ++cur.ring_count;
}

void Manager::finish_batch(std::size_t id, std::size_t keep) noexcept {
    auto& seq = sequences_[id];
    auto& cur = seq.current;
    const auto& start = seq.checkpoint;
    const auto written = cur.seq_len - start.seq_len;
    assert(keep <= written && written <= seq.batch_size);

    // Only an early abort can leave reservations for pages never acquired.
    if (written < seq.batch_size) {
        reserved_ -= pages_for(start.seq_len + seq.batch_size) - cur.page_cursor;
    }

    if (keep < written) {
        for (auto step = written; step > keep; --step) {
            if (cur.ring_head == 0) cur.ring_head = config_.window_size;
            --cur.ring_head;
            std::memcpy(rings_.data() + ring_offset(id, cur.ring_head), backup(id, step - 1),
                        config_.window_bytes);
        }
        const auto length = start.seq_len + keep;
        release_suffix(id, keep == 0 ? start.page_cursor : pages_for(length));
        if (keep == 0) {
            cur = start;
        } else {
            cur.seq_len = length;
            cur.ring_count = (std::min)(length, config_.window_size);
        }
    }
    seq.batch_size = 0;
}

Status Manager::clear(std::size_t id) noexcept {
    if (id >= sequences_.size()) return Status::invalid_sequence;
    if (sequences_[id].batch_size) return Status::busy;
    release_suffix(id, 0);
    sequences_[id].current = {};
    return Status::ok;
}

Status Manager::fork_sequence(std::size_t source, std::size_t destination) noexcept {
    if (source >= sequences_.size() || destination >= sequences_.size() || source == destination) {
        return Status::invalid_sequence;
    }
    const auto& src = sequences_[source];
    auto& dst = sequences_[destination];
    if (src.batch_size || dst.batch_size) return Status::busy;
    if (dst.current.seq_len) return Status::destination_not_empty;

    const auto full = src.current.seq_len / config_.page_size;
    const auto tail = src.current.seq_len % config_.page_size;
    if (tail && !available_pages()) return Status::out_of_pages;

    auto* table = tables_.data() + destination * table_stride_;
    for (std::size_t i = 0; i < full; ++i) {
        table[i] = mapping(source, i);
        ++refcounts_[table[i]];
    }
    // Only complete pages are shared, so a future append always has a private tail.
    if (tail) {
        table[full] = acquire_page();
        const auto index = src.current.seq_len - tail;
        std::memcpy(latent_.data() + latent_offset(destination, index),
                    latent_.data() + latent_offset(source, index), tail * config_.latent_bytes);
    }
    std::memcpy(rings_.data() + ring_offset(destination, 0),
                rings_.data() + ring_offset(source, 0), config_.window_size * config_.window_bytes);
    dst.current = src.current;
    return Status::ok;
}

Transaction::Transaction(Transaction&& other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)), id_(other.id_),
      status_(std::exchange(other.status_, Status::inactive)) {}

Transaction::~Transaction() {
    if (owner_) finish(0);
}

void Transaction::finish(std::size_t keep) noexcept {
    owner_->finish_batch(id_, keep);
    owner_ = nullptr;
    status_ = Status::inactive;
}

Status Transaction::append_tentative(TokenView token) noexcept {
    if (!owner_) return status_;
    const auto& seq = owner_->sequences_[id_];
    if (seq.current.seq_len - seq.checkpoint.seq_len == seq.batch_size) return Status::batch_full;
    if (!owner_->valid_sizes(token)) return Status::invalid_token_size;
    owner_->append_row(id_, token);
    return Status::ok;
}

Status Transaction::commit_accepted(std::size_t accepted) noexcept {
    if (!owner_) return status_;
    const auto& seq = owner_->sequences_[id_];
    if (accepted >= seq.batch_size) return Status::invalid_accept_count;
    if (seq.current.seq_len - seq.checkpoint.seq_len != seq.batch_size) {
        return Status::batch_incomplete;
    }
    finish(accepted + 1);
    return Status::ok;
}

Status Transaction::abort() noexcept {
    if (!owner_) return status_;
    finish(0);
    return Status::ok;
}

std::optional<Cursor> Manager::cursor(std::size_t id) const noexcept {
    if (id >= sequences_.size()) return std::nullopt;
    return sequences_[id].current;
}

Bytes Manager::latent_at(std::size_t id, std::size_t index) const noexcept {
    if (id >= sequences_.size() || index >= sequences_[id].current.seq_len) return {};
    return {latent_.data() + latent_offset(id, index), config_.latent_bytes};
}

Bytes Manager::window_at(std::size_t id, std::size_t index) const noexcept {
    if (id >= sequences_.size()) return {};
    const auto& cur = sequences_[id].current;
    if (index >= cur.ring_count) return {};
    const auto oldest = cur.ring_count == config_.window_size ? cur.ring_head : 0;
    const auto until_wrap = config_.window_size - oldest;
    const auto slot = index < until_wrap ? oldest + index : index - until_wrap;
    return {rings_.data() + ring_offset(id, slot), config_.window_bytes};
}

std::optional<std::size_t> Manager::page_id(std::size_t id, std::size_t logical) const noexcept {
    if (id >= sequences_.size() || logical >= sequences_[id].current.page_cursor) {
        return std::nullopt;
    }
    return mapping(id, logical);
}

std::size_t Manager::page_refcount(std::size_t page) const noexcept {
    return page < refcounts_.size() ? refcounts_[page] : 0;
}

PoolStats Manager::pool_stats() const noexcept {
    return {config_.total_pages - free_stack_.size(), free_stack_.size(), reserved_};
}

bool Manager::check_invariants() noexcept {
    const auto valid_cursor = [this](const Cursor& cur) {
        return cur.seq_len <= config_.max_sequence_length &&
               cur.ring_head == cur.seq_len % config_.window_size &&
               cur.ring_count == (std::min)(cur.seq_len, config_.window_size) &&
               cur.page_cursor == pages_for(cur.seq_len);
    };

    std::fill(audit_counts_.begin(), audit_counts_.end(), 0);
    std::size_t promised = 0;
    for (std::size_t id = 0; id < sequences_.size(); ++id) {
        const auto& seq = sequences_[id];
        const auto& cur = seq.current;
        if (!valid_cursor(cur)) return false;
        if (seq.batch_size) {
            const auto& start = seq.checkpoint;
            if (!valid_cursor(start) || seq.batch_size > config_.max_draft_count + 1 ||
                seq.batch_size > config_.max_sequence_length - start.seq_len ||
                cur.seq_len < start.seq_len || cur.seq_len - start.seq_len > seq.batch_size) {
                return false;
            }
            promised += pages_for(start.seq_len + seq.batch_size) - cur.page_cursor;
        }
        for (std::size_t i = 0; i < cur.page_cursor; ++i) {
            const auto page = mapping(id, i);
            if (page >= refcounts_.size()) return false;
            if (i == cur.seq_len / config_.page_size && refcounts_[page] != 1) return false;
            ++audit_counts_[page];
        }
    }
    if (promised != reserved_ || reserved_ > free_stack_.size() || audit_counts_ != refcounts_) {
        return false;
    }

    // Mark free pages too. Every physical page must occur in exactly one group.
    for (const auto page : free_stack_) {
        if (page >= audit_counts_.size() || audit_counts_[page] != 0) return false;
        audit_counts_[page] = 1;
    }
    return std::find(audit_counts_.begin(), audit_counts_.end(), 0) == audit_counts_.end();
}

} // namespace spec_kv
