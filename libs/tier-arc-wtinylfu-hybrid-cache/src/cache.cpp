// SPDX-License-Identifier: MIT
#include <tier_cache/cache.hpp>

#include "directory.hpp"
#include "sketch.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace tier_cache {
namespace {

using detail::Id;
using detail::mix;
using detail::nil;
using Bytes = std::uint64_t;

constexpr Bytes pack(Key key) noexcept {
    return (Bytes{key.layer} << 32) | key.expert_id;
}

constexpr Key unpack(Bytes key) noexcept {
    return {static_cast<Id>(key >> 32), static_cast<Id>(key)};
}

enum Queue : unsigned { free_nodes, pinned, window, t1, t2, b1, b2, queue_count };
constexpr bool ghost(Queue queue) noexcept { return queue == b1 || queue == b2; }

struct Node {
    std::uint64_t key = 0;
    Bytes bytes = 0;
    Id prev = nil;
    Id next = nil;
    Id slot = no_slot;
    Queue queue = free_nodes;
};

struct List {
    Id head = nil;
    Id tail = nil;
    Id count = 0;
    Bytes bytes = 0; // only resident lists carry byte sums
};

Id checked_limit(Id limit) {
    // Leaves room for two nodes per resident, a 50% full index and radix nodes.
    if (!limit || limit > (1u << 28)) throw std::invalid_argument("invalid max_entries");
    return limit;
}

struct NoSketch {};

} // namespace

template<Policy policy>
struct Cache<policy>::Impl {
    static constexpr bool hybrid = policy == Policy::hybrid;
    const Bytes capacity;
    const Id limit;
    Bytes resident = 0;
    Bytes target = 0;
    Id count = 0;
    Id victim_count = 0;
    std::array<List, queue_count> lists{};
    std::vector<Node> nodes;
    std::vector<Id> slots;
    detail::Directory index;
    std::conditional_t<hybrid, detail::Sketch, NoSketch> sketch;
    std::array<Id, max_victims> plan;
    std::array<Eviction, max_victims> victims;

    Impl(Bytes budget, Id max_entries)
        : capacity(budget), limit(checked_limit(max_entries)),
          nodes(hybrid ? 2 * limit : limit), slots(limit),
          index(static_cast<Id>(nodes.size())), sketch(make_sketch(limit)) {
        for (Id i = 0; i < limit; ++i) slots[i] = i;
        for (Id i = 0; i < nodes.size(); ++i) push(i, free_nodes);
    }

    static auto make_sketch(Id n) {
        if constexpr (hybrid) return detail::Sketch(n);
        else return NoSketch{};
    }

    void push(Id id, Queue q) noexcept {
        auto& list = lists[q];
        auto& node = nodes[id];
        node.queue = q;
        node.prev = nil;
        node.next = list.head;
        if (list.head == nil) list.tail = id;
        else nodes[list.head].prev = id;
        list.head = id;
        ++list.count;
        if (!ghost(q)) list.bytes += node.bytes;
    }

    void unlink(Id id) noexcept {
        auto& node = nodes[id];
        auto& list = lists[node.queue];
        if (node.prev == nil) list.head = node.next;
        else nodes[node.prev].next = node.next;
        if (node.next == nil) list.tail = node.prev;
        else nodes[node.next].prev = node.prev;
        --list.count;
        if (!ghost(node.queue)) list.bytes -= node.bytes;
    }

    void move_to_front(Id id, Queue q) noexcept {
        if (lists[q].head == id) return;
        unlink(id);
        push(id, q);
    }

    void recycle(Id id) noexcept {
        index.erase(nodes[id].key, mix(nodes[id].key));
        nodes[id] = {};
        push(id, free_nodes);
    }

    void evict(Id id, Id position) noexcept {
        auto& node = nodes[id];
        assert(node.queue == window || node.queue == t1 || node.queue == t2);
        victims[position] = {unpack(node.key), node.bytes, node.slot};
        unlink(id);
        resident -= node.bytes;
        slots[--count] = node.slot;
        node.slot = no_slot;
        if constexpr (hybrid) {
            // Window rejects never reached ARC and must not pollute its history.
            if (node.queue != window) {
                if (lists[b1].count + lists[b2].count == limit) {
                    const Queue larger = lists[b1].count >= lists[b2].count ? b1 : b2;
                    const Id expired = lists[larger].tail;
                    unlink(expired);
                    recycle(expired);
                }
                push(id, node.queue == t1 ? b1 : b2);
                return;
            }
        }
        recycle(id);
    }

    void adapt(Queue history, Bytes bytes) noexcept {
        const Bytes budget = capacity - lists[pinned].bytes;
        const Queue other = history == b1 ? b2 : b1;
        const Id ratio = std::max(1u, lists[other].count / lists[history].count);
        const Bytes step = ratio > budget / bytes ? budget : ratio * bytes;
        if (history == b1) target += std::min(step, budget - target);
        else target -= std::min(step, target);
    }

    // Simulate removals with two tail cursors. No resident or slot changes
    // until the entire plan fits and passes every admission comparison.
    Status select(Bytes need, bool take_window, bool force, bool from_b2,
                  unsigned score, bool contest) noexcept {
        Id recent = lists[t1].tail;
        Id frequent = lists[t2].tail;
        Bytes recent_bytes = lists[t1].bytes;
        Id n = 0;
        do {
            if (n == max_victims) return Status::victim_limit;
            Id id;
            if (take_window) {
                id = lists[window].head;
                take_window = false;
            } else if (recent != nil &&
                       (frequent == nil || recent_bytes > target ||
                        (from_b2 && recent_bytes == target))) {
                id = recent;
                recent = nodes[id].prev;
                recent_bytes -= nodes[id].bytes;
            } else {
                if (frequent == nil) return Status::no_space;
                id = frequent;
                frequent = nodes[id].prev;
            }
            if constexpr (hybrid) {
                if (!force) {
                    const unsigned opponent = sketch.estimate(mix(nodes[id].key));
                    if (score < opponent || (contest && score == opponent)) {
                        return Status::filtered;
                    }
                }
            }
            plan[n++] = id;
            if (nodes[id].bytes >= need) break;
            need -= nodes[id].bytes;
        } while (true);
        victim_count = n;
        return Status::admitted;
    }

    Status prepare(Bytes bytes, bool pin, Queue history, unsigned score) noexcept {
        const Bytes available = capacity - resident;
        if (count < limit && bytes <= available) return Status::admitted;
        const Bytes need = bytes > available ? bytes - available : 0;
        if constexpr (hybrid) {
            const Id candidate = lists[window].head;
            if (!pin && !ghost(history)) {
                if (candidate != nil && nodes[candidate].bytes >= need) {
                    // Rotate the window. Its outgoing item competes against
                    // ARC. Ties favor the established main cache.
                    const auto freq = sketch.estimate(mix(nodes[candidate].key));
                    if (freq > 1 && select(need, false, false, false, freq, true)
                                        == Status::admitted) {
                        return Status::admitted;
                    }
                    plan[0] = candidate;
                    victim_count = 1;
                    return Status::admitted;
                }
                // Growing an empty/undersized window would displace ARC.
                // Require a repeat before considering any such displacement.
                if (score == 1) return Status::filtered;
            }
            return select(need, candidate != nil, pin, history == b2, score, false);
        } else {
            return select(need, false, true, false, 0, false);
        }
    }

    Result request(Key key, Bytes bytes, bool pin) noexcept {
        victim_count = 0;
        if (!bytes) return {Status::invalid_size};
        const auto packed = pack(key);
        const auto hash = mix(packed);
        Id id = index.find(packed, hash);
        const Queue history = id == nil ? free_nodes : nodes[id].queue;
        if (id != nil && !ghost(history)) {
            auto& node = nodes[id];
            if (bytes != node.bytes) return {Status::size_mismatch};
            if (history != pinned) {
                if (pin) {
                    move_to_front(id, pinned);
                    target = std::min(target, capacity - lists[pinned].bytes);
                } else {
                    if constexpr (hybrid) sketch.record(hash);
                    move_to_front(id, hybrid ? t2 : t1);
                }
            }
            return {Status::hit, node.slot};
        }

        if (bytes > capacity - lists[pinned].bytes || lists[pinned].count == limit) {
            return {Status::no_space};
        }
        unsigned score = 0;
        if constexpr (hybrid) {
            if (!pin) {
                score = sketch.record(hash);
                if (ghost(history)) {
                    adapt(history, bytes);
                    // The ghost proves a previous access even if the door
                    // was cleared. Include any decayed count in the contest.
                    if (score == 1) score = sketch.estimate(hash);
                }
            }
        }
        const auto status = prepare(bytes, pin, history, score);
        if (status != Status::admitted) return {status};

        // Detach a returning ghost before eviction can expire its node.
        if (id != nil) unlink(id);
        for (Id i = 0; i < victim_count; ++i) evict(plan[i], i);
        if (id == nil) {
            id = lists[free_nodes].head;
            assert(id != nil);
            unlink(id);
            index.insert(packed, hash, id);
        }
        Queue destination = pin ? pinned : t1;
        if constexpr (hybrid) {
            if (!pin) {
                if (ghost(history)) destination = t2;
                else {
                    const Id outgoing = lists[window].head;
                    if (outgoing != nil) move_to_front(outgoing, t1);
                    destination = window;
                }
            }
        }
        const Id slot = slots[count++];
        auto& node = nodes[id];
        node.key = packed;
        node.bytes = bytes;
        node.slot = slot;
        push(id, destination);
        resident += bytes;
        if (pin) target = std::min(target, capacity - lists[pinned].bytes);
        assert(resident <= capacity);
        return {Status::admitted, slot};
    }

    bool valid() const {
        if (!index.valid() || resident > capacity || count > limit || lists[pinned].bytes > resident ||
            target > capacity - lists[pinned].bytes || lists[window].count > 1 ||
            lists[b1].count + lists[b2].count > limit) return false;
        if (!hybrid && (lists[window].count || lists[t2].count || lists[b1].count ||
                        lists[b2].count || target)) return false;
        std::vector<unsigned char> visited(nodes.size());
        std::vector<unsigned char> assigned(limit);
        Id active = 0, indexed = 0;
        Bytes total = 0;
        for (unsigned q = 0; q < queue_count; ++q) {
            const auto& list = lists[q];
            Id length = 0, prev = nil;
            Bytes sum = 0;
            for (Id i = list.head; i != nil; i = nodes[i].next) {
                if (i >= nodes.size() || visited[i]++) return false;
                const auto& node = nodes[i];
                if (node.queue != q || node.prev != prev) return false;
                ++length;
                prev = i;
                if (q == free_nodes) {
                    if (node.bytes || node.slot != no_slot) return false;
                    continue;
                }
                if (!node.bytes || index.find(node.key, mix(node.key)) != i) return false;
                ++indexed;
                if (ghost(node.queue)) {
                    if (node.slot != no_slot) return false;
                    continue;
                }
                if (node.slot >= limit || assigned[node.slot]++ ||
                    node.bytes > capacity - total) return false;
                ++active;
                total += node.bytes;
                sum += node.bytes;
            }
            if (list.tail != prev || list.count != length || list.bytes != sum) return false;
        }
        for (Id i = count; i < limit; ++i) {
            if (slots[i] >= limit || assigned[slots[i]]++) return false;
        }
        return active == count && total == resident && index.size() == indexed &&
               indexed + lists[free_nodes].count == nodes.size();
    }
};

template<Policy P>
Cache<P>::Cache(Bytes capacity, Id limit) : impl_(std::make_unique<Impl>(capacity, limit)) {}

template<Policy P> Cache<P>::~Cache() = default;

template<Policy P>
Result Cache<P>::access(Key key, Bytes bytes) noexcept { return impl_->request(key, bytes, false); }

template<Policy P>
Result Cache<P>::pin(Key key, Bytes bytes) noexcept { return impl_->request(key, bytes, true); }

template<Policy P>
std::optional<Entry> Cache<P>::lookup(Key key) const noexcept {
    const auto packed = pack(key);
    const auto id = impl_->index.find(packed, mix(packed));
    if (id == nil || ghost(impl_->nodes[id].queue)) return std::nullopt;
    const auto& node = impl_->nodes[id];
    return Entry{node.bytes, node.slot, node.queue == pinned};
}

template<Policy P>
std::span<const Eviction> Cache<P>::evictions() const noexcept {
    return {impl_->victims.data(), impl_->victim_count};
}

template<Policy P> Bytes Cache<P>::capacity_bytes() const noexcept { return impl_->capacity; }
template<Policy P> Bytes Cache<P>::resident_bytes() const noexcept { return impl_->resident; }
template<Policy P> Bytes Cache<P>::pinned_bytes() const noexcept { return impl_->lists[pinned].bytes; }
template<Policy P> Id Cache<P>::resident_count() const noexcept { return impl_->count; }
template<Policy P> Bytes Cache<P>::recency_target_bytes() const noexcept { return impl_->target; }
template<Policy P> bool Cache<P>::check_invariants() const { return impl_->valid(); }

template class Cache<Policy::hybrid>;
template class Cache<Policy::lru>;

} // namespace tier_cache
