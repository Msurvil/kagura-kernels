#include "detail.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace ngram::detail {

Index Shard::find(RowId id, std::uint64_t hash) const noexcept {
    Index pos = home(hash);
    while (index[pos] != none && slots[index[pos]].id != id)
        pos = (pos + 1) & index_mask;
    return index[pos];
}

void Shard::add(Index slot, std::uint64_t hash) noexcept {
    Index pos = home(hash);
    while (index[pos] != none) pos = (pos + 1) & index_mask;
    index[pos] = slot;
}

void Shard::erase(Index slot) noexcept {
    Index hole = home(mix(slots[slot].id));
    while (index[hole] != slot) hole = (hole + 1) & index_mask;
    // Move each later entry whose probe sequence passes through the hole.
    // Modular distances handle a cluster spanning the table boundary.
    for (Index p = (hole + 1) & index_mask; index[p] != none; p = (p + 1) & index_mask) {
        const Index start = home(mix(slots[index[p]].id));
        if (((hole - start) & index_mask) < ((p - start) & index_mask)) {
            index[hole] = index[p];
            hole = p;
        }
    }
    index[hole] = none;
}

} // namespace ngram::detail

namespace ngram {

RowView::RowView(RowView&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), pins_(std::exchange(other.pins_, nullptr)) {}

RowView& RowView::operator=(RowView&& other) noexcept {
    if (this != &other) {
        reset();
        data_ = std::exchange(other.data_, nullptr);
        pins_ = std::exchange(other.pins_, nullptr);
    }
    return *this;
}

void RowView::reset() noexcept {
    if (pins_) {
        pins_->fetch_sub(1, std::memory_order_release);
        pins_ = nullptr;
        data_ = nullptr;
    }
}

void HotRowCache::find_and_pin(detail::Shard& shard, RowId id, std::uint64_t hash,
                               RowView& view, std::size_t count) {
    const auto slot = shard.find(id, hash);
    shard.record(id, slot, count);
    if (slot == detail::none) return;
    // The shard lock excludes recycling until this pin is visible. The
    // release on reset pairs with the writer's acquire before any overwrite.
    view.pins_ = &shard.slots[slot].pins;
    view.pins_->fetch_add(count, std::memory_order_relaxed);
    view.data_ = shard.payload + slot * shard.stride;
}

RowView HotRowCache::lookup(RowId id) {
    const auto hash = detail::mix(id);
    auto& shard = shards_[hash & (config_.shards - 1)];
    RowView view;
    std::lock_guard lock(shard.mutex);
    find_and_pin(shard, id, hash, view, 1);
    return view;
}

std::size_t HotRowCache::lookup_batch(std::span<const RowId> ids,
                                      std::span<RowView> views,
                                      std::span<std::size_t> miss_indices) {
    const auto n = ids.size();
    if (views.size() < n || miss_indices.size() < n)
        throw std::invalid_argument("lookup outputs too short");
    if (n == 0) return 0;

    // Build per-shard chains backwards to preserve request order within
    // each shard. No operation holds two shard locks at once.
    std::array<std::size_t, max_shards> first;
    std::fill_n(first.begin(), config_.shards, n);
    for (auto i = n; i-- > 0;) {
        views[i].reset();
        const auto s = detail::mix(ids[i]) & (config_.shards - 1);
        views[i].link_ = first[s];
        first[s] = i;
        miss_indices[i] = n;
    }

    const auto duplicate = n + 1;
    // Defer a contended shard once. A second pass blocks instead of spinning.
    std::array<unsigned char, max_shards> deferred;
    std::size_t pending = 0;
    for (std::size_t step = 0; step < config_.shards + pending; ++step) {
        const bool retry = step >= config_.shards;
        const auto s = retry ? deferred[step - config_.shards] : step;
        if (first[s] == n) continue;
        auto& shard = shards_[s];
        std::unique_lock lock(shard.mutex, std::defer_lock);
        if (retry) {
            lock.lock();
        } else if (!lock.try_lock()) {
            deferred[pending++] = static_cast<unsigned char>(s);
            continue;
        }
        for (auto i = first[s]; i != n;) {
            auto& view = views[i];
            auto next = view.link_;
            std::size_t run = 1;
            while (next != n && ids[next] == ids[i]) {
                ++run;
                next = views[next].link_;
            }
            const auto hash = detail::mix(ids[i]);
            find_and_pin(shard, ids[i], hash, view, run);
            for (auto j = view.link_; j != next;) {
                auto& copy = views[j];
                j = copy.link_;
                copy.pins_ = view.pins_;
                copy.data_ = view.data_;
                copy.link_ = duplicate;
            }
            if (!view) {
                // Reuse the outputs as a chained hash set of first misses.
                auto& head = miss_indices[hash % n];
                auto p = head;
                while (p != n && ids[p] != ids[i]) p = views[p].link_;
                if (p == n) {
                    view.link_ = head;
                    head = i;
                } else {
                    view.link_ = duplicate;
                }
            }
            i = next;
        }
    }
    std::size_t count = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!views[i] && views[i].link_ != duplicate) miss_indices[count++] = i;
    }
    return count;
}

InsertResult HotRowCache::write(RowId id, std::span<const std::byte> bytes) {
    const auto hash = detail::mix(id);
    auto& shard = shards_[hash & (config_.shards - 1)];
    std::lock_guard lock(shard.mutex);
    auto slot = shard.find(id, hash);
    const bool update = slot != detail::none;
    if (update) {
        if (shard.slots[slot].pins.load(std::memory_order_acquire)) return InsertResult::busy;
    } else {
        slot = shard.acquire();
        if (slot == detail::none) return InsertResult::busy;
        shard.slots[slot].id = id;
        shard.add(slot, hash);
        shard.admit(slot);
    }
    std::memcpy(shard.payload + slot * shard.stride, bytes.data(), bytes.size());
    return update ? InsertResult::updated : InsertResult::inserted;
}

InsertResult HotRowCache::insert(RowId id, std::span<const std::byte> bytes) {
    if (bytes.size() != config_.row_bytes) throw std::invalid_argument("wrong row size");
    return write(id, bytes);
}

std::size_t HotRowCache::insert_batch(std::span<const RowInput> rows,
                                      std::span<InsertResult> results) {
    if (!results.empty() && results.size() < rows.size())
        throw std::invalid_argument("insert output too short");
    for (const auto& row : rows) {
        if (row.bytes.size() != config_.row_bytes) throw std::invalid_argument("wrong row size");
    }
    std::size_t written = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto result = write(rows[i].id, rows[i].bytes);
        if (!results.empty()) results[i] = result;
        if (result != InsertResult::busy) ++written;
    }
    return written;
}

} // namespace ngram
