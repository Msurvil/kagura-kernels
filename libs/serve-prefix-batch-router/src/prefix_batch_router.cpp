#include "prefix_router/prefix_batch_router.hpp"
#include "radix_forest.hpp"

#include <algorithm>
#include <cassert>
#include <limits>
#include <stdexcept>
#include <vector>

namespace prefix_router {
namespace {

using detail::Index;
using detail::Key;
using detail::RadixForest;
constexpr Index root = 1;
constexpr auto max64 = std::numeric_limits<std::uint64_t>::max();

struct Node {
    Index parent{};
    Token token{};
    Index depth{};
    Index children{}; // Root of the sparse token map
    Index waiters{};  // Root of the ordered set of waiting requests below this node
    Index front{};
    Index demand{};   // Waiting plus active requests through this node
    Index resident_children{};
    bool resident{};
    std::uint64_t touched{};
};

struct Entry {
    RequestId id{};
    Milliseconds arrival{};
    std::uint64_t order{};
    Index last{};
    Index prev{};
    Index next{};
    std::uint8_t tier{};
    bool active{};
};

std::uint64_t batches(Index count, Index width) noexcept {
    return count ? 1 + (count - 1) / width : 0;
}

Config validate(Config c) {
    if (c.policy != Policy::FCFS && c.policy != Policy::LPM &&
        c.policy != Policy::PrefixAwareFair) {
        throw std::invalid_argument("unknown scheduling policy");
    }
    if (!c.max_requests) {
        throw std::invalid_argument("max_requests must be positive");
    }
    if (c.policy == Policy::PrefixAwareFair &&
        (!c.guaranteed_batch_size || !c.dispatch_interval_ms ||
         batches(c.max_requests, c.guaranteed_batch_size) > c.max_wait_ms / c.dispatch_interval_ms)) {
        throw std::invalid_argument("service guarantee cannot drain the queue before max_wait_ms");
    }
    // One path per live request, plus an entirely disjoint cache and the root.
    const auto paths = std::uint64_t{c.max_requests} * c.max_prompt_tokens;
    if (paths + c.kv_capacity_tokens + 1 >= detail::leaf_bit ||
        paths + c.max_requests >= detail::leaf_bit) {
        throw std::length_error("router capacities exceed the index range");
    }
    return c;
}

} // namespace

struct PrefixBatchRouter::Impl {
    const Config cfg;
    const Index node_limit;
    std::vector<Node> nodes;
    std::vector<Entry> entries;
    std::vector<Index> path;
    RadixForest children;
    RadixForest ids;
    RadixForest waiters;
    RadixForest choices;
    RadixForest victims;
    Index id_root{}, choice_root{}, victim_root{};
    Index next_node = root + 1, free_node{};
    Index next_entry = 1, free_entry{};
    Index head{}, tail{}, focus{};
    Index queued{}, running{}, resident{};
    Milliseconds time{};
    Statistics stats{};

    explicit Impl(Config c)
        : cfg(c),
          node_limit(c.max_requests * c.max_prompt_tokens + c.kv_capacity_tokens + 1),
          nodes(node_limit + 1), entries(c.max_requests + 1), path(c.max_prompt_tokens + 1),
          children(node_limit), ids(c.max_requests),
          waiters(c.policy == Policy::FCFS ? 0 : c.max_requests * (c.max_prompt_tokens + 1)),
          choices(c.policy == Policy::FCFS ? 0 : node_limit),
          victims(c.kv_capacity_tokens + 1) {}

    Index lookup(RequestId id) const noexcept {
        const auto i = ids.probe(id_root, Key<1>{id});
        return i && entries[i].id == id ? i : 0;
    }

    Index child(Index parent, Token token) const noexcept {
        const auto i = children.probe(nodes[parent].children, Key<1>{token});
        return i && nodes[i].token == token ? i : 0;
    }

    Index extend(Index parent, Token token) noexcept {
        if (const auto i = child(parent, token)) {
            return i;
        }
        const auto i = free_node ? free_node : next_node++;
        assert(i <= node_limit);
        if (free_node) {
            free_node = nodes[i].parent;
        }
        nodes[i] = Node{parent, token, nodes[parent].depth + 1};
        children.insert(nodes[parent].children, i, [this](Index j) {
            return Key<1>{nodes[j].token};
        });
        return i;
    }

    // Completion walks from the tip to the root. Eviction removes only cache
    // leaves. In both cases an unreferenced node has no remaining children.
    void prune(Index i) noexcept {
        auto& n = nodes[i];
        if (i != root && !n.demand && !n.resident) {
            assert(!n.children);
            children.erase(nodes[n.parent].children, Key<1>{n.token});
            n.parent = free_node;
            free_node = i;
        }
    }

    Key<3> wait_key(Index i) const noexcept {
        const auto& e = entries[i];
        if (cfg.policy == Policy::LPM) {
            return {0, 0, e.order};
        }
        // At a common scheduling time, earlier arrival means greater age.
        return {e.arrival, 255u - e.tier, e.order};
    }

    Index risk(const Node& n) const noexcept {
        return n.resident ? cfg.max_requests + 1 - n.demand : 0;
    }

    bool candidate(Index i) const noexcept {
        const auto& n = nodes[i];
        return n.front && (i == root || n.resident ||
                           (cfg.policy == Policy::PrefixAwareFair && n.demand > 1));
    }

    // Each eligible prefix contributes its best waiter. The hottest class is
    // resident, followed by cold shared prefixes and finally the root fallback.
    // Equal depths partition the queue, so the final order field is unique.
    Key<5> choice_key(Index i) const noexcept {
        const auto& n = nodes[i];
        const auto w = wait_key(n.front);
        const auto depth = (std::uint64_t{n.resident} << 32) | n.depth;
        const auto pressure = cfg.policy == Policy::PrefixAwareFair ? risk(n) : 0;
        return {max64 - depth, max64 - pressure, w[0], w[1], w[2]};
    }

    Key<3> victim_key(Index i) const noexcept {
        const auto& n = nodes[i];
        return {n.demand, n.touched, i};
    }

    void add_victim(Index i) noexcept {
        victims.insert(victim_root, i, [this](Index j) { return victim_key(j); });
    }

    // Remove old keys before mutating a prefix, then reindex the new state.
    void detach(Index i) noexcept {
        const auto& n = nodes[i];
        if (candidate(i)) {
            choices.erase(choice_root, choice_key(i));
        }
        if (n.resident && !n.resident_children) {
            victims.erase(victim_root, victim_key(i));
        }
    }

    void attach(Index i) noexcept {
        auto& n = nodes[i];
        n.front = waiters.first(n.waiters);
        if (candidate(i)) {
            choices.insert(choice_root, i, [this](Index j) { return choice_key(j); });
        }
        if (n.resident && !n.resident_children) {
            add_victim(i);
        }
    }

    void admit_at(Index i, Index slot) noexcept {
        detach(i);
        auto& n = nodes[i];
        ++n.demand;
        if (cfg.policy != Policy::FCFS) {
            waiters.insert(n.waiters, slot, [this](Index j) { return wait_key(j); });
        }
        attach(i);
    }

    Status enqueue(Request request, Milliseconds now) noexcept {
        if (now < time) return Status::clock_regression;
        if (request.tokens.size() > cfg.max_prompt_tokens) return Status::prompt_too_long;
        if (lookup(request.id)) return Status::duplicate_id;
        if (queued + running == cfg.max_requests) return Status::full;
        if (stats.admitted == max64) return Status::sequence_exhausted;

        time = now;
        const auto slot = free_entry ? free_entry : next_entry++;
        auto& e = entries[slot];
        if (free_entry) {
            free_entry = e.next;
        }
        e = Entry{request.id, now, ++stats.admitted, root, tail, 0, request.priority_tier};
        ids.insert(id_root, slot, [this](Index j) { return Key<1>{entries[j].id}; });
        if (tail) entries[tail].next = slot;
        else head = slot;
        tail = slot;
        ++queued;
        admit_at(root, slot);
        for (const Token token : request.tokens) {
            e.last = extend(e.last, token);
            admit_at(e.last, slot);
            ++stats.prefix_steps;
        }
        return Status::ok;
    }

    Score inspect(const Entry& e, Milliseconds now, Index* route = nullptr) const noexcept {
        Score s{0, 0, now - e.arrival, e.tier, 0};
        for (auto i = e.last; i != root; i = nodes[i].parent) {
            const auto& n = nodes[i];
            if (route) route[n.depth] = i;
            if (!s.shared_prefix_tokens && (n.demand > 1 || n.resident)) {
                s.shared_prefix_tokens = n.depth;
            }
            if (n.resident && !s.resident_prefix_tokens) {
                s.resident_prefix_tokens = n.depth;
                s.kv_eviction_risk = risk(n);
                if (!route) break;
            }
        }
        return s;
    }

    void evict() noexcept {
        const auto i = victims.first(victim_root);
        assert(i);
        auto& n = nodes[i];
        detach(i);
        n.resident = false;
        --resident;
        auto& parent = nodes[n.parent];
        --parent.resident_children;
        if (parent.resident && !parent.resident_children) {
            add_victim(n.parent);
        }
        attach(i);
        prune(i);
        ++stats.evicted_tokens;
        ++stats.prefix_steps;
    }

    void publish(Index i, Index slot) noexcept {
        auto& n = nodes[i];
        detach(i);
        if (cfg.policy != Policy::FCFS) {
            waiters.erase(n.waiters, wait_key(slot));
        }
        if (i != root && n.depth <= cfg.kv_capacity_tokens &&
            (n.parent == root || nodes[n.parent].resident)) {
            if (!n.resident) {
                auto& parent = nodes[n.parent];
                if (parent.resident && !parent.resident_children) {
                    victims.erase(victim_root, victim_key(n.parent));
                }
                ++parent.resident_children;
                n.resident = true;
                ++resident;
            }
            n.touched = stats.dispatched;
        }
        attach(i);
        // The just-computed token competes for space too. If it loses,
        // the remainder of this path cannot become resident.
        if (resident > cfg.kv_capacity_tokens) evict();
        if (n.resident && n.front) focus = i;
    }

    Dispatch take(Milliseconds guard_age) noexcept {
        const auto fair = cfg.policy == Policy::PrefixAwareFair;
        const auto urgent = fair && time - entries[head].arrival >= guard_age;
        Index slot = head;
        if (!urgent && cfg.policy != Policy::FCFS) {
            const auto prefix = fair && focus ? focus : choices.first(choice_root);
            slot = nodes[prefix].front;
        }
        auto& e = entries[slot];
        path[0] = root;
        const auto score = inspect(e, time, path.data());
        const auto length = nodes[e.last].depth;
        const auto misses = length - score.resident_prefix_tokens;
        if (e.prev) entries[e.prev].next = e.next;
        else head = e.next;
        if (e.next) entries[e.next].prev = e.prev;
        else tail = e.prev;
        e.active = true;
        --queued;
        ++running;
        ++stats.dispatched;
        stats.prompt_tokens += length;
        stats.reused_tokens += score.resident_prefix_tokens;
        stats.requests_with_hits += score.resident_prefix_tokens != 0;
        stats.deadline_overrides += urgent;
        stats.late_dispatches += score.wait_age_ms > cfg.max_wait_ms;
        stats.max_observed_wait_ms = std::max(stats.max_observed_wait_ms, score.wait_age_ms);

        focus = 0;
        for (Index depth = 0; depth <= length; ++depth) {
            publish(path[depth], slot);
        }
        stats.prefix_steps += std::uint64_t{length} * 2;
        return {e.id, score, misses, urgent};
    }

    BatchResult dispatch(Milliseconds now, std::span<Dispatch> out) noexcept {
        if (now < time) return {Status::clock_regression, 0};
        if (cfg.policy == Policy::PrefixAwareFair &&
            out.size() < std::min(queued, cfg.guaranteed_batch_size)) {
            return {Status::insufficient_batch, 0};
        }
        time = now;
        const auto count = std::min<std::size_t>(queued, out.size());
        // Reserve enough future slots for every survivor, even if the oldest
        // is bypassed. If that is unsafe, take FIFO until it becomes safe or
        // we have advanced every survivor by a full guaranteed batch.
        auto guard_age = cfg.max_wait_ms;
        if (cfg.policy == Policy::PrefixAwareFair) {
            const auto left = queued - static_cast<Index>(count);
            guard_age -= batches(left, cfg.guaranteed_batch_size) * cfg.dispatch_interval_ms;
        }
        for (std::size_t i = 0; i < count; ++i) {
            out[i] = take(guard_age);
        }
        return {Status::ok, count};
    }

    Status complete(RequestId id) noexcept {
        const auto slot = lookup(id);
        if (!slot) return Status::unknown_id;
        auto& e = entries[slot];
        if (!e.active) return Status::not_active;
        for (auto i = e.last; i;) {
            const auto parent = nodes[i].parent;
            detach(i);
            --nodes[i].demand;
            attach(i);
            prune(i);
            i = parent;
            stats.prefix_steps += i != 0;
        }
        ids.erase(id_root, Key<1>{id});
        e.next = free_entry;
        free_entry = slot;
        --running;
        ++stats.completed;
        return Status::ok;
    }
};

PrefixBatchRouter::PrefixBatchRouter(Config c) : impl_(std::make_unique<Impl>(validate(c))) {}
PrefixBatchRouter::~PrefixBatchRouter() = default;

Status PrefixBatchRouter::enqueue(Request request, Milliseconds now) noexcept {
    return impl_->enqueue(request, now);
}

BatchResult PrefixBatchRouter::dispatch(Milliseconds now, std::span<Dispatch> out) noexcept {
    return impl_->dispatch(now, out);
}

Status PrefixBatchRouter::complete(RequestId id) noexcept {
    return impl_->complete(id);
}

bool PrefixBatchRouter::score(RequestId id, Milliseconds now, Score& out) const noexcept {
    const auto slot = impl_->lookup(id);
    if (!slot || impl_->entries[slot].active || now < impl_->time) return false;
    out = impl_->inspect(impl_->entries[slot], now);
    return true;
}

std::size_t PrefixBatchRouter::cached_prefix(std::span<const Token> tokens) const noexcept {
    auto i = root;
    std::size_t count = 0;
    for (const auto token : tokens) {
        i = impl_->child(i, token);
        if (!i || !impl_->nodes[i].resident) break;
        ++count;
    }
    return count;
}

std::size_t PrefixBatchRouter::waiting() const noexcept { return impl_->queued; }
std::size_t PrefixBatchRouter::active() const noexcept { return impl_->running; }
std::size_t PrefixBatchRouter::resident_tokens() const noexcept { return impl_->resident; }
const Statistics& PrefixBatchRouter::statistics() const noexcept { return impl_->stats; }

} // namespace prefix_router
