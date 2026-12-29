// SPDX-License-Identifier: MIT
#include "wddm/graph_cache.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <stdexcept>

namespace wddm {
namespace {

constexpr std::size_t hash_key(const GraphKey& key) noexcept {
    // The table is process-local, so the packing order can follow native endianness.
    const auto shape = std::bit_cast<std::uint64_t>(std::array{key.batch_m, key.seq_bucket});
    auto bits = shape * 0x9e3779b185ebca87ULL;
    bits ^= std::rotl(key.active_mask * 0xc2b2ae3d27d4eb4fULL, 23);
    bits += key.adapter_epoch * 0x165667b19e3779f9ULL;
    bits ^= bits >> 32;
    bits *= 0xd6e8feb86659fd93ULL;
    return static_cast<std::size_t>(bits ^ (bits >> 32));
}

} // namespace

GraphCache::GraphCache(std::size_t capacity, std::uint64_t max_graph_vram_bytes,
                       Destroy destroy, void* context)
    : destroy_(destroy), context_(context) {
    if (!destroy_) {
        throw std::invalid_argument("GraphCache requires a destroy callback");
    }
    if (capacity > nodes_.max_size() || capacity > std::bit_floor(slots_.max_size()) / 2) {
        throw std::length_error("GraphCache capacity too large");
    }

    slots_.resize(std::bit_ceil(std::max<std::size_t>(4, capacity * 2)), none);
    nodes_.resize(capacity);
    for (auto i = capacity; i != 0; --i) {
        nodes_[i - 1].next = free_head_;
        free_head_ = i - 1;
    }
    stats_.max_graph_vram_bytes = max_graph_vram_bytes;
}

GraphCache::~GraphCache() noexcept {
    clear();
}

std::size_t GraphCache::find(const GraphKey& key) const noexcept {
    const auto mask = slots_.size() - 1;
    auto slot = hash_key(key) & mask;
    for (;;) {
        const auto id = slots_[slot];
        if (id == none || (id != deleted && nodes_[id].key == key)) {
            return id;
        }
        slot = (slot + 1) & mask;
    }
}

void GraphCache::index_node(std::size_t id) noexcept {
    const auto mask = slots_.size() - 1;
    auto slot = hash_key(nodes_[id].key) & mask;
    while (slots_[slot] != none && slots_[slot] != deleted) {
        slot = (slot + 1) & mask;
    }
    if (slots_[slot] == none) {
        ++occupied_;
    }
    slots_[slot] = id;
    nodes_[id].slot = slot;
}

GraphHandle GraphCache::lookup(const GraphKey& key) noexcept {
    const auto id = find(key);
    if (id == none) {
        ++stats_.misses;
        return nullptr;
    }

    ++stats_.hits;
    if (id != mru_ && !nodes_[id].info.pinned) {
        unlink(id);
        link_front(id);
    }
    return nodes_[id].info.handle;
}

std::optional<GraphInfo> GraphCache::peek(const GraphKey& key) const noexcept {
    const auto id = find(key);
    if (id == none) {
        return std::nullopt;
    }
    return nodes_[id].info;
}

// Only unpinned nodes are linked. The tail is always the next eligible victim.
void GraphCache::link_front(std::size_t id) noexcept {
    auto& node = nodes_[id];
    node.prev = none;
    node.next = mru_;
    if (mru_ != none) {
        nodes_[mru_].prev = id;
    } else {
        lru_ = id;
    }
    mru_ = id;
}

void GraphCache::unlink(std::size_t id) noexcept {
    const auto& node = nodes_[id];
    if (node.prev != none) {
        nodes_[node.prev].next = node.next;
    } else {
        mru_ = node.next;
    }
    if (node.next != none) {
        nodes_[node.next].prev = node.prev;
    } else {
        lru_ = node.prev;
    }
}

bool GraphCache::set_pinned(const GraphKey& key, bool pinned) noexcept {
    const auto id = find(key);
    if (id == none) {
        return false;
    }
    auto& info = nodes_[id].info;
    if (info.pinned != pinned) {
        if (pinned) {
            unlink(id);
            ++stats_.pinned_count;
            stats_.pinned_vram_bytes += info.estimated_vram_bytes;
        } else {
            link_front(id);
            --stats_.pinned_count;
            stats_.pinned_vram_bytes -= info.estimated_vram_bytes;
        }
        info.pinned = pinned;
    }
    return true;
}

void GraphCache::release(std::size_t id) noexcept {
    auto& node = nodes_[id];
    const auto info = node.info;
    if (info.pinned) {
        --stats_.pinned_count;
        stats_.pinned_vram_bytes -= info.estimated_vram_bytes;
    } else {
        unlink(id);
    }

    --stats_.live_instantiations;
    stats_.live_vram_bytes -= info.estimated_vram_bytes;
    slots_[node.slot] = deleted;
    node.info = {};
    node.next = free_head_;
    free_head_ = id;
    destroy_(context_, info.handle);
}

void GraphCache::evict_lru() noexcept {
    ++stats_.evictions;
    release(lru_);
}

bool GraphCache::make_room(std::uint64_t bytes) noexcept {
    // Preflight both limits before the first eviction. Subtraction also handles
    // UINT64_MAX budgets without overflowing a live + incoming sum.
    if (stats_.pinned_count == capacity() ||
        bytes > stats_.max_graph_vram_bytes - stats_.pinned_vram_bytes) {
        return false;
    }
    while (stats_.live_instantiations == capacity() ||
           stats_.live_vram_bytes > stats_.max_graph_vram_bytes - bytes) {
        evict_lru();
    }
    return true;
}

void GraphCache::adopt(const GraphKey& key, GraphInfo info) noexcept {
    // Keep at least one quarter of the slots empty. Rebuild only on admission,
    // in the existing storage, so individual removals never walk a probe chain.
    if (occupied_ >= slots_.size() * 3 / 4) {
        std::fill(slots_.begin(), slots_.end(), none);
        occupied_ = 0;
        for (std::size_t i = 0; i < capacity(); ++i) {
            if (nodes_[i].info.handle) {
                index_node(i);
            }
        }
    }

    const auto id = free_head_;
    auto& node = nodes_[id];
    free_head_ = node.next;
    node.key = key;
    node.info = info;
    index_node(id);
    if (info.pinned) {
        ++stats_.pinned_count;
        stats_.pinned_vram_bytes += info.estimated_vram_bytes;
    } else {
        link_front(id);
    }
    ++stats_.live_instantiations;
    stats_.live_vram_bytes += info.estimated_vram_bytes;
}

InsertResult GraphCache::insert(GraphKey key, GraphHandle handle,
                                std::uint64_t estimated_vram_bytes, bool pinned) noexcept {
    if (!handle) {
        return InsertResult::null_handle;
    }
    if (find(key) != none) {
        return InsertResult::duplicate_key;
    }
    if (!make_room(estimated_vram_bytes)) {
        return InsertResult::insufficient_space;
    }
    adopt(key, {handle, estimated_vram_bytes, pinned});
    return InsertResult::inserted;
}

bool GraphCache::set_budget(std::uint64_t max_graph_vram_bytes) noexcept {
    if (stats_.pinned_vram_bytes > max_graph_vram_bytes) {
        return false;
    }
    while (stats_.live_vram_bytes > max_graph_vram_bytes) {
        evict_lru();
    }
    stats_.max_graph_vram_bytes = max_graph_vram_bytes;
    return true;
}

bool GraphCache::erase(const GraphKey& key) noexcept {
    const auto id = find(key);
    if (id == none) {
        return false;
    }
    release(id);
    return true;
}

void GraphCache::clear() noexcept {
    for (std::size_t i = 0; i < capacity(); ++i) {
        if (nodes_[i].info.handle) {
            release(i);
        }
    }
    std::fill(slots_.begin(), slots_.end(), none);
    occupied_ = 0;
}

} // namespace wddm
