#include "longctx/arena.hpp"
#include "checked.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>

namespace longctx {
namespace {

// Grow page tables geometrically while keeping KV payload allocation exact.
template<class T>
void reserve_entries(std::vector<T>& table, std::size_t needed) {
    if (needed <= table.capacity()) return;
    const auto next = table.capacity() <= table.max_size() / 2 ? table.capacity() * 2 : needed;
    table.reserve(std::max(next, needed));
}

} // namespace

ElasticKvArena::ElasticKvArena(std::size_t dimension, std::size_t pages_per_slab)
    : dimension_(detail::positive(dimension)), slab_pages_(detail::positive(pages_per_slab)),
      page_floats_(detail::product(dimension_, 2 * block_tokens)),
      slab_bytes_(detail::product(detail::product(page_floats_, sizeof(float)), slab_pages_)) {}

float* ElasticKvArena::data(std::size_t slot) const noexcept {
    return slabs_[slot / slab_pages_].get() + (slot % slab_pages_) * page_floats_;
}

ElasticKvArena::ReadView::ReadView(const ElasticKvArena& arena, SequenceId id)
    : lock_(arena.mutex_), arena_(arena), sequence_(arena.sequences_.at(id)) {}

KvPage ElasticKvArena::ReadView::page(std::size_t id) const {
    const float* base = arena_.data(sequence_.pages.at(id));
    const auto tokens = std::min(block_tokens, size() - id * block_tokens);
    const auto length = tokens * dimension();
    return {{base, length}, {base + block_tokens * dimension(), length}, tokens};
}

void ElasticKvArena::create(SequenceId id) {
    std::unique_lock lock(mutex_);
    if (!sequences_.try_emplace(id).second) throw std::invalid_argument("duplicate sequence");
}

void ElasticKvArena::ensure_free(std::size_t pages) {
    if (pages <= free_.size()) return;
    const auto missing = pages - free_.size();
    const auto extra = 1 + (missing - 1) / slab_pages_;
    const auto bytes = detail::product(extra, slab_bytes_);
    if (bytes > std::numeric_limits<std::size_t>::max() - slabs_.size() * slab_bytes_ ||
        bytes > std::numeric_limits<std::uint64_t>::max() - allocated_) {
        throw std::length_error("KV allocation overflow");
    }
    const auto old_count = slabs_.size();
    const auto new_count = old_count + extra;
    const auto capacity = new_count * slab_pages_;
    reserve_entries(slots_, capacity);
    reserve_entries(free_, capacity);
    reserve_entries(slabs_, new_count);
    try {
        while (slabs_.size() < new_count) {
            slabs_.push_back(std::make_unique_for_overwrite<float[]>(slab_bytes_ / sizeof(float)));
        }
    } catch (...) {
        slabs_.resize(old_count);
        throw;
    }
    // The free list always has enough capacity to return every page without allocating.
    for (auto i = capacity; i > slots_.size(); --i) free_.push_back(i - 1);
    slots_.resize(capacity);
    allocated_ += bytes;
    peak_ = std::max(peak_, new_count * slab_bytes_);
}

void ElasticKvArena::shrink(Sequence& sequence, std::size_t tokens) noexcept {
    while (sequence.pages.size() > block_count(tokens)) {
        const auto slot = sequence.pages.back();
        slots_[slot] = {};
        free_.push_back(slot);
        sequence.pages.pop_back();
    }
    live_tokens_ -= sequence.tokens - tokens;
    sequence.tokens = tokens;
}

void ElasticKvArena::resize(SequenceId id, std::size_t tokens) {
    std::unique_lock lock(mutex_);
    auto& sequence = sequences_.at(id);
    if (tokens <= sequence.tokens) {
        shrink(sequence, tokens);
    } else {
        const auto needed = block_count(tokens);
        detail::product(needed, page_bytes());
        auto& pages = sequence.pages;
        reserve_entries(pages, needed);
        ensure_free(needed - pages.size());
        while (pages.size() < needed) {
            const auto slot = free_.back();
            free_.pop_back();
            slots_[slot] = {&sequence, pages.size()};
            pages.push_back(slot);
        }
        // Both recycled pages and the truncated tail of a partial page may contain old data.
        for (auto t = sequence.tokens; t < tokens;) {
            const auto offset = t % block_tokens;
            const auto n = std::min(tokens - t, block_tokens - offset);
            float* key = data(pages[t / block_tokens]) + offset * dimension_;
            std::fill_n(key, n * dimension_, 0.0f);
            std::fill_n(key + block_tokens * dimension_, n * dimension_, 0.0f);
            t += n;
        }
        live_tokens_ += tokens - sequence.tokens;
        sequence.tokens = tokens;
    }
    sequence.idle = false;
}

void ElasticKvArena::write(SequenceId id, std::size_t first, std::span<const float> keys,
                           std::span<const float> values) {
    std::unique_lock lock(mutex_);
    auto& sequence = sequences_.at(id);
    if (keys.size() != values.size() || keys.size() % dimension_) {
        throw std::invalid_argument("inconsistent KV data");
    }
    if (first > sequence.tokens || keys.size() / dimension_ > sequence.tokens - first) {
        throw std::out_of_range("write outside sequence");
    }
    while (!keys.empty()) {
        const auto offset = first % block_tokens;
        const auto n = std::min(keys.size() / dimension_, block_tokens - offset);
        float* dst = data(sequence.pages[first / block_tokens]) + offset * dimension_;
        std::copy_n(keys.data(), n * dimension_, dst);
        std::copy_n(values.data(), n * dimension_, dst + block_tokens * dimension_);
        keys = keys.subspan(n * dimension_);
        values = values.subspan(n * dimension_);
        first += n;
    }
    sequence.idle = false;
}

void ElasticKvArena::set_idle(SequenceId id, bool idle) {
    std::unique_lock lock(mutex_);
    sequences_.at(id).idle = idle;
}

void ElasticKvArena::release(SequenceId id) {
    std::unique_lock lock(mutex_);
    shrink(sequences_.at(id), 0);
    sequences_.erase(id);
    if (sequences_.empty()) compact_locked();
}

std::size_t ElasticKvArena::evict_idle() {
    std::unique_lock lock(mutex_);
    const auto before = sequences_.size();
    for (auto it = sequences_.begin(); it != sequences_.end();) {
        if (it->second.idle) {
            shrink(it->second, 0);
            it = sequences_.erase(it);
        } else {
            ++it;
        }
    }
    compact_locked();
    return before - sequences_.size();
}

std::size_t ElasticKvArena::compact_locked() noexcept {
    const auto live = slots_.size() - free_.size();
    auto end = slots_.size();
    for (std::size_t hole = 0; hole < live; ++hole) {
        if (slots_[hole].owner) continue;
        do { --end; } while (!slots_[end].owner);
        std::memcpy(data(hole), data(end), page_bytes());
        slots_[hole] = slots_[end];
        slots_[hole].owner->pages[slots_[hole].logical] = hole;
        slots_[end] = {};
    }
    const auto kept = live ? 1 + (live - 1) / slab_pages_ : 0;
    const auto bytes = (slabs_.size() - kept) * slab_bytes_;
    slabs_.resize(kept);
    slots_.resize(kept * slab_pages_);
    free_.clear();
    for (auto i = slots_.size(); i > live; --i) free_.push_back(i - 1);
    reclaimed_ += bytes;
    return bytes;
}

std::size_t ElasticKvArena::compact() {
    std::unique_lock lock(mutex_);
    return compact_locked();
}

void ElasticKvArena::drain() {
    std::unique_lock lock(mutex_);
    reclaimed_ += slabs_.size() * slab_bytes_;
    live_tokens_ = 0;
    decltype(sequences_){}.swap(sequences_);
    decltype(slabs_){}.swap(slabs_);
    decltype(slots_){}.swap(slots_);
    decltype(free_){}.swap(free_);
}

ArenaStats ElasticKvArena::stats() const {
    std::shared_lock lock(mutex_);
    return {sequences_.size(), live_tokens_, slots_.size() - free_.size(),
            slabs_.size() * slab_bytes_, peak_, allocated_, reclaimed_};
}

} // namespace longctx
