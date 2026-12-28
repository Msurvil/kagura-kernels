// SPDX-License-Identifier: MIT
#include "moe_cache/cache.hpp"

#include <algorithm>
#include <bit>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace moe_cache {

std::string_view name(Policy policy) {
    switch (policy) {
    case Policy::lru: return "LRU";
    case Policy::lfu_aging: return "LFU-Aging";
    case Policy::arc: return "ARC";
    case Policy::w_tinylfu: return "W-TinyLFU";
    case Policy::pinned_hot_arc: return "PinnedHot+ARC";
    }
    throw std::invalid_argument("unknown policy");
}

namespace {

using Index = std::size_t;
constexpr Index none = no_slot;
constexpr Index fixed_group = 64;
constexpr Index recent = 0, frequent = 1, b1 = 2, b2 = 3;
constexpr Index window = 0, probation = 1, protected_q = 2;

// Four independent rows, two saturating counters per byte. Decay one column
// per eight samples, spreading the work evenly over the entire aging period.
class Sketch {
public:
    explicit Sketch(Index capacity) {
        if (capacity == 0) return;
        width_ = std::bit_ceil(std::max<Index>(16, capacity * 2));
        door_.resize(width_ / 2);
        counters_.resize(2 * width_);
    }

    void record(Expert id) noexcept {
        if (++ticks_ == 8) {
            ticks_ = 0;
            // Four Bloom bits expire alongside each sketch column.
            door_[cursor_ / 2] &= static_cast<unsigned char>(cursor_ % 2 == 0 ? 0xf0U : 0x0fU);
            for (Index row = 0; row < 4; ++row) {
                const auto pos = row * width_ + cursor_;
                put(pos, get(pos) / 2);
            }
            cursor_ = (cursor_ + 1) & (width_ - 1);
        }
        const auto a = door_index(id, 4);
        const auto b = door_index(id, 5);
        if (!test(a) || !test(b)) {
            door_[a / 8] |= bit(a);
            door_[b / 8] |= bit(b);
            return;
        }
        for (Index row = 0; row < 4; ++row) {
            const auto pos = row * width_ + column(id, row);
            const auto value = get(pos);
            if (value != 15) put(pos, value + 1);
        }
    }

    unsigned estimate(Expert id) const noexcept {
        unsigned result = 15;
        for (Index row = 0; row < 4; ++row) {
            result = std::min(result, get(row * width_ + column(id, row)));
        }
        return result + (test(door_index(id, 4)) && test(door_index(id, 5)) ? 1U : 0U);
    }

private:
    static unsigned char bit(Index i) noexcept {
        return static_cast<unsigned char>(1U << (i % 8));
    }
    bool test(Index pos) const noexcept { return (door_[pos / 8] & bit(pos)) != 0; }
    static Index hash(Expert id, Index row) noexcept {
        Count x = id + (row + 1) * 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return static_cast<Index>(x ^ (x >> 31));
    }
    Index column(Expert id, Index row) const noexcept {
        return hash(id, row) & (width_ - 1);
    }
    Index door_index(Expert id, Index row) const noexcept {
        return hash(id, row) & (4 * width_ - 1);
    }
    unsigned get(Index pos) const noexcept {
        return (static_cast<unsigned>(counters_[pos / 2]) >> ((pos % 2) * 4)) & 15U;
    }
    void put(Index pos, unsigned v) noexcept {
        const auto shift = (pos % 2) * 4;
        auto& byte = counters_[pos / 2];
        byte = static_cast<unsigned char>((byte & ~(15U << shift)) | (v << shift));
    }
    Index width_{}, cursor_{}, ticks_{};
    std::vector<unsigned char> door_, counters_;
};

struct Node {
    Index prev{none}, next{none}, group{none}, slot{none};
    Count key{};
    bool fixed{};
};
struct Queue {
    Index first{none}, last{none}, size{}; // size includes temporarily detached pins
};
struct Slot {
    Expert owner{none};
    Index next{none};
};
struct Admission {
    bool accepted;
    Expert victim;
};

// One intrusive link pair per expert. An ARC ghost has a group but no slot.
// Pins are detached from victim lists without changing logical membership.
class Store {
public:
    Store(Index n, Index capacity, Policy policy, std::span<const Count> training)
        : nodes_(n), slots_(capacity), policy_(policy), dynamic_(capacity),
          sketch_(policy == Policy::w_tinylfu ? capacity : 0) {
        for (auto i = capacity; i > 0; --i) {
            slots_[i - 1].next = free_;
            free_ = i - 1;
        }
        if (policy == Policy::pinned_hot_arc && capacity > 1 && !training.empty()) {
            std::vector<Expert> ranking(n);
            std::iota(ranking.begin(), ranking.end(), Expert{0});
            std::sort(ranking.begin(), ranking.end(), [&](Expert a, Expert b) {
                return training[a] != training[b] ? training[a] > training[b] : a < b;
            });
            const auto limit = std::max<Index>(1, capacity / 4);
            for (Index i = 0; i < limit && training[ranking[i]] > 0; ++i) {
                nodes_[ranking[i]].fixed = true;
                --dynamic_;
            }
        }
        if (capacity > 0) {
            window_limit_ = std::max<Index>(1, capacity / 16);
            protected_limit_ = (capacity - window_limit_) * 4 / 5;
        }
    }

    Index capacity() const noexcept { return slots_.size(); }
    Index used() const noexcept { return used_; }
    Index slot(Expert id) const noexcept { return nodes_[id].slot; }
    bool contains(Expert id) const noexcept { return slot(id) != none; }

    void record(Expert id) noexcept {
        if (policy_ == Policy::w_tinylfu && capacity() != 0) sketch_.record(id);
    }

    void pin(Expert id) noexcept {
        if (!nodes_[id].fixed) unlink(id);
    }

    // Promotion from RAM releases an already detached pin, leaving no ghost.
    void release(Expert id) noexcept {
        auto& node = nodes_[id];
        --queues_[node.group].size;
        node.group = none;
        slots_[node.slot] = {none, free_};
        free_ = node.slot;
        node.slot = none;
        --used_;
    }

    void finish(Expert id, bool hit) noexcept {
        auto& node = nodes_[id];
        if (node.fixed) return;
        if (hit) {
            if (is_arc()) {
                regroup(id, frequent);
            } else if (policy_ == Policy::lfu_aging) {
                node.key = std::min(age_ + 63, std::max(age_, node.key) + 1);
                regroup(id, bucket(node.key));
            } else if (policy_ == Policy::w_tinylfu && node.group == probation &&
                       protected_limit_ > 0) {
                if (size(protected_q) == protected_limit_ && front(protected_q) != none) {
                    move_front(protected_q, probation);
                }
                if (size(protected_q) < protected_limit_) regroup(id, protected_q);
            }
        }
        // Other evictions during this batch may have raised the LFU floor.
        if (policy_ == Policy::lfu_aging && node.key < age_) {
            node.key = age_;
            regroup(id, bucket(age_));
        }
        link(id);
    }

    // A promotion consumes its pinned source only after admission succeeds,
    // before assigning the destination slot. A rejection retains that source.
    Admission admit(Expert id, bool pinned, Store* source = nullptr) noexcept {
        if (nodes_[id].fixed) {
            if (source) source->release(id);
            install(id, fixed_group, true);
            ++fixed_used_;
            return {true, none};
        }
        if (dynamic_ == 0) return {false, none};
        const bool full = used_ - fixed_used_ == dynamic_;
        Index group = 0;
        Expert victim = none;
        if (is_arc()) {
            if (full && front(recent) == none && front(frequent) == none) return {false, none};
            const auto ghost = nodes_[id].group;
            if (ghost == b1 || ghost == b2) {
                adjust_target(ghost);
                forget(id);
                group = frequent;
            }
            if (full) {
                const bool prefer_recent = size(recent) > target_ ||
                    (size(recent) == target_ && ghost == b2);
                Index q = prefer_recent ? recent : frequent;
                if (front(q) == none) q = 1 - q;
                victim = evict(q);
                regroup(victim, q == recent ? b1 : b2);
                link(victim);
            }
        } else if (policy_ == Policy::w_tinylfu) {
            if (!tiny_admit(id, group, victim)) return {false, none};
        } else {
            if (full) {
                if (mask_ == 0) return {false, none};
                Index q = 0;
                if (policy_ == Policy::lfu_aging) {
                    const auto offset = std::countr_zero(std::rotr(mask_, static_cast<int>(bucket(age_))));
                    q = (bucket(age_) + static_cast<Index>(offset)) % 64;
                    age_ = nodes_[front(q)].key;
                }
                victim = evict(q);
            }
            if (policy_ == Policy::lfu_aging) {
                nodes_[id].key = age_ + 1;
                group = bucket(age_ + 1);
            }
        }
        if (source) source->release(id);
        install(id, group, pinned);
        if (is_arc()) {
            if (size(recent) + size(b1) > dynamic_) forget(front(b1));
            if (size(b1) + size(b2) > dynamic_) forget(front(b2));
        }
        return {true, victim};
    }

    bool valid() const noexcept;

private:
    bool is_arc() const noexcept {
        return policy_ == Policy::arc || policy_ == Policy::pinned_hot_arc;
    }
    static Index bucket(Count key) noexcept { return static_cast<Index>(key % 64); }
    Index size(Index q) const noexcept { return queues_[q].size; }
    Expert front(Index q) const noexcept { return queues_[q].first; }

    void unlink(Expert id) noexcept {
        auto& node = nodes_[id];
        auto& queue = queues_[node.group];
        if (node.prev != none) nodes_[node.prev].next = node.next;
        else queue.first = node.next;
        if (node.next != none) nodes_[node.next].prev = node.prev;
        else queue.last = node.prev;
        if (queue.first == none) mask_ &= ~(Count{1} << node.group);
        node.prev = node.next = none;
    }
    void link(Expert id) noexcept {
        auto& node = nodes_[id];
        auto& queue = queues_[node.group];
        node.prev = queue.last;
        if (queue.last == none) queue.first = id;
        else nodes_[queue.last].next = id;
        queue.last = id;
        mask_ |= Count{1} << node.group;
    }
    void regroup(Expert id, Index group) noexcept {
        auto& node = nodes_[id];
        if (node.group != none) --queues_[node.group].size;
        node.group = group;
        ++queues_[group].size;
    }
    void move_front(Index from, Index to) noexcept {
        const auto id = front(from);
        unlink(id);
        regroup(id, to);
        link(id);
    }
    void forget(Expert id) noexcept {
        unlink(id);
        --queues_[nodes_[id].group].size;
        nodes_[id].group = none;
    }
    Expert evict(Index q) noexcept {
        const auto victim = front(q);
        unlink(victim);
        release(victim);
        return victim;
    }
    void install(Expert id, Index group, bool pinned) noexcept {
        nodes_[id].slot = free_;
        auto& dest = slots_[free_];
        free_ = dest.next;
        dest = {id, none};
        ++used_;
        if (group == fixed_group) nodes_[id].group = fixed_group;
        else {
            regroup(id, group);
            if (!pinned) link(id);
        }
    }

    void adjust_target(Index ghost) noexcept {
        if (ghost == b1) {
            target_ = std::min(dynamic_, target_ + std::max<Index>(1, size(b2) / size(b1)));
        } else {
            target_ -= std::min(target_, std::max<Index>(1, size(b1) / size(b2)));
        }
    }

    // The window LRU competes for the main segment. If every window entry
    // is pinned, the incoming item itself competes or uses a free main slot.
    bool tiny_admit(Expert id, Index& group, Expert& victim) noexcept {
        if (size(window) < window_limit_) return true;
        const auto candidate = front(window);
        const bool main_full = size(probation) + size(protected_q) == dynamic_ - window_limit_;
        const auto q = front(probation) == none ? protected_q : probation;
        if (candidate == none) {
            if (main_full) {
                if (front(q) == none || sketch_.estimate(id) <= sketch_.estimate(front(q))) {
                    return false;
                }
                victim = evict(q);
            }
            group = probation;
        } else if (!main_full) {
            move_front(window, probation);
        } else if (front(q) != none && sketch_.estimate(candidate) > sketch_.estimate(front(q))) {
            victim = evict(q);
            move_front(window, probation);
        } else {
            victim = evict(window);
        }
        return true;
    }

    std::vector<Node> nodes_;
    std::vector<Slot> slots_;
    std::array<Queue, 64> queues_{};
    Policy policy_;
    Index dynamic_, free_{none}, used_{}, fixed_used_{};
    Index target_{}, window_limit_{}, protected_limit_{};
    Count age_{}, mask_{};
    Sketch sketch_;
};

bool Store::valid() const noexcept {
    if (fixed_used_ > capacity() - dynamic_ || used_ < fixed_used_ ||
        used_ - fixed_used_ > dynamic_ || target_ > dynamic_) return false;
    if (is_arc() && (size(recent) + size(b1) > dynamic_ ||
                     size(b1) + size(b2) > dynamic_)) return false;
    if (policy_ == Policy::w_tinylfu &&
        (size(window) > window_limit_ || size(protected_q) > protected_limit_ ||
         size(probation) + size(protected_q) > dynamic_ - window_limit_)) return false;

    Index available = 0;
    for (Index i = free_; i != none; i = slots_[i].next) {
        if (i >= capacity() || slots_[i].owner != none || ++available > capacity()) return false;
    }
    if (available + used_ != capacity()) return false;
    Index occupants = 0, fixed = 0, grouped = 0;
    for (Index id = 0; id < nodes_.size(); ++id) {
        const auto& node = nodes_[id];
        if (node.slot != none) {
            if (node.slot >= capacity() || slots_[node.slot].owner != id) return false;
            ++occupants;
            if (node.fixed) {
                if (node.group != fixed_group) return false;
                ++fixed;
                continue;
            }
            if (node.group >= queues_.size() || (is_arc() && node.group > frequent)) return false;
            if (policy_ == Policy::lfu_aging &&
                (bucket(node.key) != node.group || node.key < age_ || node.key - age_ > 63)) {
                return false;
            }
        } else if (node.group != none && !(is_arc() && (node.group == b1 || node.group == b2))) {
            return false;
        }
        if (node.group != none) ++grouped;
    }
    if (occupants != used_ || fixed != fixed_used_) return false;
    Index linked = 0;
    for (Index q = 0; q < queues_.size(); ++q) {
        Index count = 0, prev = none;
        for (Index id = front(q); id != none; id = nodes_[id].next) {
            if (id >= nodes_.size() || ++count > nodes_.size() || nodes_[id].prev != prev ||
                nodes_[id].group != q) return false;
            prev = id;
        }
        if (count != size(q) || prev != queues_[q].last ||
            ((mask_ & (Count{1} << q)) != 0) != (count != 0)) return false;
        linked += count;
    }
    return grouped == linked;
}

struct Request {
    Expert id;
    Tier origin;
};

} // namespace

struct LayerCache::Impl {
    Store hot, warm;
    std::vector<Request> batch;
    std::vector<unsigned char> seen;

    Impl(Index n, Budget budget, Policy policy, std::span<const Count> training)
        : hot(n, budget.vram, policy, training),
          warm(n, budget.ram, policy == Policy::pinned_hot_arc ? Policy::arc : policy, {}),
          batch(n), seen(n) {}

    Batch run(std::span<const Expert> route) noexcept {
        Batch hits;
        Index count = 0;
        for (auto id : route) {
            if (seen[id] != 0) continue;
            seen[id] = 1;
            hot.record(id);
            Tier origin = Tier::nvme;
            if (hot.contains(id)) {
                origin = Tier::vram;
                hot.pin(id);
                ++hits.vram;
            } else {
                warm.record(id);
                if (warm.contains(id)) {
                    origin = Tier::ram;
                    warm.pin(id);
                    ++hits.ram;
                } else {
                    ++hits.nvme;
                }
            }
            batch[count++] = {id, origin};
        }
        // All batch-entry residents are protected, including late requests.
        for (Index i = 0; i < count; ++i) {
            const auto [id, origin] = batch[i];
            if (origin == Tier::vram) continue;
            const auto incoming = hot.admit(id, true, origin == Tier::ram ? &warm : nullptr);
            if (incoming.accepted) {
                if (incoming.victim != none) warm.admit(incoming.victim, false);
            } else if (origin == Tier::nvme) {
                // Batch exceeds cache or admission was denied. Stream the
                // weights to execution, retaining a warm copy when possible.
                warm.admit(id, true);
            }
        }
        for (Index i = 0; i < count; ++i) {
            const auto [id, origin] = batch[i];
            if (hot.contains(id)) hot.finish(id, origin == Tier::vram);
            else if (warm.contains(id)) warm.finish(id, origin == Tier::ram);
            seen[id] = 0;
        }
        return hits;
    }
};

LayerCache::LayerCache(Index n, Budget budget, Policy policy, std::span<const Count> frequencies) {
    if (budget.vram > n || budget.ram > n - budget.vram ||
        (!frequencies.empty() && frequencies.size() != n)) {
        throw std::invalid_argument("invalid layer capacity or histogram");
    }
    (void)name(policy);
    impl_ = std::make_unique<Impl>(n, budget, policy, frequencies);
}
LayerCache::~LayerCache() = default;
LayerCache::LayerCache(LayerCache&&) noexcept = default;
LayerCache& LayerCache::operator=(LayerCache&&) noexcept = default;

Batch LayerCache::access(std::span<const Expert> route) {
    for (auto id : route) {
        if (id >= experts()) throw std::out_of_range("expert ID");
    }
    return impl_->run(route);
}

Location LayerCache::locate(Expert id) const {
    if (id >= experts()) throw std::out_of_range("expert ID");
    if (impl_->hot.contains(id)) return {Tier::vram, impl_->hot.slot(id)};
    if (impl_->warm.contains(id)) return {Tier::ram, impl_->warm.slot(id)};
    return {};
}
Index LayerCache::experts() const noexcept { return impl_->seen.size(); }
Budget LayerCache::capacity() const noexcept { return {impl_->hot.capacity(), impl_->warm.capacity()}; }
Budget LayerCache::used() const noexcept { return {impl_->hot.used(), impl_->warm.used()}; }

bool LayerCache::valid() const noexcept {
    for (Index id = 0; id < experts(); ++id) {
        if ((impl_->hot.contains(id) && impl_->warm.contains(id)) || impl_->seen[id]) return false;
    }
    return impl_->hot.valid() && impl_->warm.valid();
}

} // namespace moe_cache
