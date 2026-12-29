// SPDX-License-Identifier: MIT
#include "kv_radix/prefix_cache.hpp"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace kv_radix {
namespace detail {

// Keys borrow immutable storage from stable map nodes. A parent pointer is
// unique for the lifetime of every edge that names it.
struct Edge {
    NamespaceId ns;
    Page* parent;
    std::span<const Token> block;

    bool operator==(const Edge& other) const noexcept {
        return ns == other.ns && parent == other.parent &&
               std::equal(block.begin(), block.end(), other.block.begin(), other.block.end());
    }
};

struct EdgeHash {
    std::size_t operator()(const Edge& edge) const noexcept {
        std::uint64_t h = edge.ns.tenant_id;
        auto mix = [&](std::uint64_t value) {
            h ^= value + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix(edge.ns.adapter_id);
        mix(std::hash<const Page*>{}(edge.parent));
        for (Token token : edge.block) mix(token);
        // Spread low-entropy token and tenant IDs over power-of-two stripes.
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        return static_cast<std::size_t>(h ^ (h >> 33));
    }
};

struct Shard {
    std::shared_mutex mutex;
    std::unordered_map<Edge, Page*, EdgeHash> edges;

    Page* find(const Edge& edge) const {
        auto it = edges.find(edge);
        return it == edges.end() ? nullptr : it->second;
    }
};

struct Tenant {
    TenantPolicy policy;
    std::size_t used = 0;
    bool configured = false;
    Page* head = nullptr;
};

using Deadline = std::optional<Tick>;

static Deadline later(Deadline a, Deadline b) noexcept {
    if (!a || !b) return std::nullopt;
    return std::max(*a, *b);
}

struct Page {
    PageId id;
    NamespaceId ns;
    Page* parent;
    std::vector<Token> block;
    std::size_t stripe;
    std::size_t depth;
    Tenant* owner;
    std::uint32_t weight;
    Deadline deadline;
    std::size_t children = 0;
    std::optional<ReleaseReason> retired;
    std::atomic<std::uint64_t> touched{0};
    // One reference for membership in the index and one per lease.
    std::atomic<std::size_t> refs{1};
    // Intrusive membership avoids allocation during commit. Ceiling-only
    // pressure needs to inspect just this tenant, even across many adapters.
    Page* previous = nullptr;
    Page* next = nullptr;

    Page(PageId page_id, const Edge& edge, std::size_t shard, Tenant* tenant,
         EntryOptions options)
        : id(page_id), ns(edge.ns), parent(edge.parent),
          block(edge.block.begin(), edge.block.end()), stripe(shard),
          depth(parent ? parent->depth + 1 : 1), owner(tenant),
          weight(static_cast<std::uint32_t>(tenant->policy.priority_weight) *
                 options.priority_weight),
          deadline(options.expires_at) {}

    Edge edge() const noexcept { return {ns, parent, block}; }

    void touch(std::uint64_t stamp) noexcept {
        auto old = touched.load(std::memory_order_relaxed);
        while (old < stamp && !touched.compare_exchange_weak(
                   old, stamp, std::memory_order_relaxed)) {}
    }
};

struct Candidate {
    Page* page;
    std::uint64_t age;

    // Compare age / weight exactly, without floating point or overflowing
    // products. The two remainders and weights fit in 32 bits.
    bool operator<(const Candidate& other) const noexcept {
        const auto a = page->weight;
        const auto b = other.page->weight;
        if (age / a != other.age / b) return age / a < other.age / b;
        const auto lhs = (age % a) * b;
        const auto rhs = (other.age % b) * a;
        if (lhs != rhs) return lhs < rhs;
        if (age != other.age) return age < other.age;
        return page->id > other.page->id;
    }
};

struct Plan {
    std::vector<Page*> victims;
    std::vector<std::unique_lock<std::shared_mutex>> locks;
};

using Registry = std::map<PageId, Page>;

struct State {
    const std::size_t capacity;
    const std::size_t width;
    std::vector<Shard> shards;
    ReleaseCallback release;
    // Only structural changes need policy. Never wait for it under a stripe.
    // Readers and refreshes lock one stripe. Lease drops only enter policy
    // for the last retired reference.
    std::mutex policy;
    std::map<TenantId, Tenant> tenants;
    Registry pages;
    std::size_t retired_count = 0;
    Tick now = 0;
    std::atomic<std::uint64_t> sequence{0};

    State(const Config& config, ReleaseCallback callback)
        : capacity(config.capacity_pages), width(config.tokens_per_page),
          shards(config.shard_count), release(std::move(callback)) {
        if (!capacity || !width || shards.empty() || !release)
            throw std::invalid_argument("positive cache dimensions and a callback are required");
        for (const auto& [id, limits] : config.tenants) {
            if (!limits.priority_weight || limits.min_reserved_pages > limits.max_pages ||
                limits.min_reserved_pages > capacity)
                throw std::invalid_argument("invalid tenant policy");
            tenants.emplace(id, Tenant{limits, 0, true});
        }
    }

    std::size_t stripe(NamespaceId ns, std::span<const Token> tokens) const noexcept {
        return EdgeHash{}({ns, nullptr, tokens.first(width)}) % shards.size();
    }

    std::uint64_t next_stamp() noexcept {
        return sequence.fetch_add(1, std::memory_order_relaxed) + 1;
    }

    // Simulate leaf removal. No counters or indexes change until admission
    // succeeds. Local and global heaps share the same recency snapshot.
    Plan select(std::size_t wanted, Tenant* incoming = nullptr, std::size_t adding = 0,
                std::size_t local_needed = 0, Page* keep = nullptr,
                Shard* already_locked = nullptr) {
        Plan plan;
        if (!wanted) return plan;
        plan.victims.reserve(wanted);
        plan.locks.resize(shards.size());
        const auto stamp = sequence.load(std::memory_order_relaxed);
        std::vector<Candidate> local, others;
        std::unordered_map<Page*, std::size_t> lost_children;
        std::unordered_map<Tenant*, std::size_t> removed;

        auto offer = [&](Page& p, bool heap_ready) {
            if (&p == keep || p.retired || p.refs.load(std::memory_order_relaxed) != 1) return;
            auto& heap = p.owner == incoming ? local : others;
            const auto last = p.touched.load(std::memory_order_relaxed);
            heap.push_back({&p, stamp - std::min(last, stamp)});
            if (heap_ready) std::push_heap(heap.begin(), heap.end());
        };
        if (local_needed == wanted) {
            for (auto* p = incoming->head; p; p = p->next)
                if (!p->children) offer(*p, false);
        } else {
            for (auto& [id, p] : pages)
                if (!p.children) offer(p, false);
        }
        std::make_heap(local.begin(), local.end());
        std::make_heap(others.begin(), others.end());

        while (plan.victims.size() < wanted) {
            const bool forced = plan.victims.size() < local_needed;
            if (local.empty() && (forced || others.empty())) break;
            auto& heap = forced || others.empty() ||
                                 (!local.empty() && others.front() < local.front())
                             ? local : others;
            std::pop_heap(heap.begin(), heap.end());
            Page* p = heap.back().page;
            heap.pop_back();
            auto& count = removed[p->owner];
            const auto remaining = p->owner->used - count;
            const auto floor = p->owner->policy.min_reserved_pages;
            const auto extra = p->owner == incoming ? adding : 0;
            if (remaining <= floor && extra <= floor - remaining) continue;

            auto& shard = shards[p->stripe];
            auto& lock = plan.locks[p->stripe];
            if (&shard != already_locked && !lock.owns_lock())
                lock = std::unique_lock(shard.mutex);
            // A lookup could have pinned the leaf since we sampled it.
            if (p->refs.load(std::memory_order_acquire) != 1) continue;
            ++count;
            plan.victims.push_back(p);
            Page* parent = p->parent;
            if (parent && ++lost_children[parent] == parent->children) offer(*parent, true);
        }
        return plan;
    }

    void charge(Page& p) noexcept {
        p.next = p.owner->head;
        if (p.next) p.next->previous = &p;
        p.owner->head = &p;
        ++p.owner->used;
    }

    void uncharge(Page& p) noexcept {
        if (p.previous) p.previous->next = p.next;
        else p.owner->head = p.next;
        if (p.next) p.next->previous = p.previous;
        if (--p.owner->used == 0 && !p.owner->configured) tenants.erase(p.ns.tenant_id);
    }

    void commit(const Plan& plan, std::vector<Release>& events) {
        events.reserve(plan.victims.size());
        for (Page* p : plan.victims) {
            events.push_back({p->ns, p->id, ReleaseReason::eviction});
            shards[p->stripe].edges.erase(p->edge());
            if (p->parent) --p->parent->children;
            uncharge(*p);
            pages.erase(p->id);
        }
    }

    InsertResult admit(NamespaceId ns, std::span<const Token> tokens,
                       std::span<const PageId> ids, EntryOptions options,
                       std::vector<Release>& events);

    void notify(Release event) const noexcept { release(event); }

    // Index detachment and lease drops race to surrender the last reference.
    // Exactly one side observes 1 -> 0 and owns the release.
    void unpin(Page* tail) noexcept {
        while (tail) {
            Page* parent = tail->parent;
            if (tail->refs.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::unique_lock guard(policy);
                Release event{tail->ns, tail->id, *tail->retired};
                --retired_count;
                uncharge(*tail);
                pages.erase(tail->id);
                guard.unlock();
                notify(event);
            }
            tail = parent;
        }
    }

    std::size_t detach(ReleaseReason reason, Tick tick);
    bool audit();
};

InsertResult State::admit(NamespaceId ns, std::span<const Token> tokens,
                          std::span<const PageId> ids, EntryOptions options,
                          std::vector<Release>& events) {
    if (ids.empty() || tokens.size() % width || tokens.size() / width != ids.size() ||
        !options.priority_weight) return InsertResult::invalid_input;
    if (ids.size() > capacity) return InsertResult::no_space;
    const auto index = stripe(ns, tokens);
    auto& shard = shards[index];
    std::unique_lock guard(policy, std::defer_lock);
    std::unique_lock write(shard.mutex);
    Page* tail = nullptr;
    std::size_t matched = 0;
    for (;;) {
        // Watermark changes take every stripe. A pure refresh can extend
        // deadlines and update recency under the target stripe alone.
        if (options.expires_at && *options.expires_at <= now) return InsertResult::expired;
        tail = nullptr;
        for (matched = 0; matched < ids.size(); ++matched) {
            auto* p = shard.find({ns, tail, tokens.subspan(matched * width, width)});
            if (!p) break;
            if (p->id != ids[matched]) return InsertResult::conflict;
            tail = p;
        }
        if (matched == ids.size() || guard.owns_lock() || guard.try_lock()) break;
        // A structural writer may be waiting for this stripe. Drop it,
        // take locks in policy-first order and revalidate the path once.
        write.unlock();
        guard.lock();
        write.lock();
    }
    const auto adding = ids.size() - matched;
    if (adding) {
        // A staged map keeps addresses stable even when ownership moves.
        std::map<TenantId, Tenant> new_tenant;
        auto it = tenants.find(ns.tenant_id);
        Tenant* owner = it == tenants.end() ? &new_tenant[ns.tenant_id] : &it->second;
        const auto limit = owner->policy.max_pages;
        if (ids.size() > limit) return InsertResult::no_space;
        Page* keep = tail;
        Registry staged;
        for (std::size_t i = matched; i < ids.size(); ++i) {
            if (pages.contains(ids[i])) return InsertResult::conflict;
            Edge edge{ns, tail, tokens.subspan(i * width, width)};
            auto [pos, fresh] = staged.try_emplace(ids[i], ids[i], edge, index, owner, options);
            if (!fresh) return InsertResult::conflict;
            tail = &pos->second;
        }
        const auto free = capacity - pages.size();
        const auto local_free = limit - owner->used;
        const auto required = adding > free ? adding - free : 0;
        const auto local = adding > local_free ? adding - local_free : 0;
        const auto wanted = std::max(required, local);
        auto plan = select(wanted, owner, adding, local, keep, &shard);
        if (plan.victims.size() < wanted) return InsertResult::no_space;

        // Finish all allocating work before changing the existing tree.
        events.reserve(wanted);
        try {
            for (auto& [id, page] : staged) shard.edges.emplace(page.edge(), &page);
        } catch (...) {
            for (auto& [id, page] : staged) shard.edges.erase(page.edge());
            throw;
        }
        tenants.merge(new_tenant);
        for (auto& [id, page] : staged) charge(page);
        commit(plan, events);
        for (auto& [id, page] : staged)
            if (page.parent) ++page.parent->children;
        pages.merge(staged);
    }

    const auto stamp = next_stamp();
    for (Page* p = tail; p; p = p->parent) {
        p->touch(stamp);
        // An ancestor must remain live at least as long as every descendant.
        p->deadline = later(p->deadline, options.expires_at);
    }
    return adding ? InsertResult::inserted : InsertResult::refreshed;
}

std::size_t State::detach(ReleaseReason reason, Tick tick) {
    Registry released;
    std::size_t detached = 0;
    {
        std::lock_guard guard(policy);
        const bool closing = reason == ReleaseReason::shutdown;
        std::vector<std::unique_lock<std::shared_mutex>> locks;
        if (!closing) {
            if (tick <= now) return 0;
            locks.reserve(shards.size());
            for (auto& shard : shards) locks.emplace_back(shard.mutex);
            now = tick;
        }
        // On shutdown only lease releases may race us. First unlink edges
        // while all parent pointers are valid, regardless of page ID order.
        auto due = [&](const Page& p) {
            return !p.retired && (closing || (p.deadline && *p.deadline <= now));
        };
        for (auto& [id, p] : pages) {
            if (!due(p)) continue;
            shards[p.stripe].edges.erase(p.edge());
            if (p.parent) --p.parent->children;
        }
        for (auto it = pages.begin(); it != pages.end();) {
            auto current = it++;
            auto& p = current->second;
            if (!due(p)) continue;
            ++detached;
            p.retired = reason;
            if (p.refs.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                uncharge(p);
                released.insert(released.end(), pages.extract(current));
            } else {
                ++retired_count;
            }
        }
    }
    for (const auto& [id, p] : released) notify({p.ns, id, reason});
    return detached;
}

bool State::audit() {
    // Freeze structure and deadlines. Readers may continue to change the
    // atomic pin counts and recency, neither of which is summed.
    std::lock_guard guard(policy);
    std::vector<std::shared_lock<std::shared_mutex>> locks;
    locks.reserve(shards.size());
    for (auto& shard : shards) locks.emplace_back(shard.mutex);
    if (pages.size() > capacity) return false;
    std::unordered_map<Tenant*, std::size_t> charges;
    std::unordered_map<Page*, std::size_t> children;
    std::size_t retired = 0;
    std::size_t indexed = 0;
    for (auto& shard : shards) indexed += shard.edges.size();
    for (auto& [id, p] : pages) {
        auto owner = tenants.find(p.ns.tenant_id);
        if (owner == tenants.end() || &owner->second != p.owner || p.id != id ||
            p.stripe >= shards.size() || p.block.size() != width || !p.weight ||
            !p.touched.load(std::memory_order_relaxed)) return false;
        ++charges[p.owner];
        const auto* found = shards[p.stripe].find(p.edge());
        if (p.retired) {
            if (found == &p || p.children) return false;
            ++retired;
            continue;
        }
        if (found != &p || p.refs.load(std::memory_order_relaxed) == 0 ||
            (p.deadline && *p.deadline <= now)) return false;
        if (auto* parent = p.parent) {
            auto pos = pages.find(parent->id);
            if (pos == pages.end() || &pos->second != parent || parent->retired ||
                parent->stripe != p.stripe || parent->ns != p.ns ||
                p.depth != parent->depth + 1 ||
                parent->deadline != later(parent->deadline, p.deadline)) return false;
            ++children[parent];
        } else if (p.depth != 1 || p.stripe != stripe(p.ns, p.block)) {
            return false;
        }
    }
    for (auto& [id, p] : pages)
        if (p.children != children[&p]) return false;
    for (auto& [id, tenant] : tenants) {
        if (tenant.used != charges[&tenant] || tenant.used > tenant.policy.max_pages ||
            (!tenant.configured && !tenant.used)) return false;
        std::size_t linked = 0;
        Page* previous = nullptr;
        for (Page* p = tenant.head; p; p = p->next) {
            if (++linked > tenant.used || p->owner != &tenant || p->previous != previous ||
                p->ns.tenant_id != id) return false;
            previous = p;
        }
        if (linked != tenant.used) return false;
    }
    return retired == retired_count && indexed + retired == pages.size();
}

} // namespace detail

Lease::Lease(Lease&& other) noexcept { *this = std::move(other); }

Lease& Lease::operator=(Lease&& other) noexcept {
    if (this != &other) {
        reset();
        state_ = std::move(other.state_);
        ids_ = std::move(other.ids_);
        tail_ = std::exchange(other.tail_, nullptr);
        other.ids_.clear();
    }
    return *this;
}

Lease::~Lease() { reset(); }

void Lease::reset() noexcept {
    if (!tail_) return;
    auto state = std::move(state_);
    ids_.clear();
    state->unpin(std::exchange(tail_, nullptr));
}

std::size_t Lease::matched_tokens() const noexcept {
    return state_ ? ids_.size() * state_->width : 0;
}

PrefixCache::PrefixCache(Config config, ReleaseCallback release)
    : state_(std::make_shared<detail::State>(config, std::move(release))) {}

PrefixCache::~PrefixCache() {
    state_->detach(ReleaseReason::shutdown, 0);
}

Lease PrefixCache::lookup(NamespaceId ns, std::span<const Token> tokens) const {
    Lease result;
    auto& state = *state_;
    const auto width = state.width;
    if (tokens.size() < width) return result;
    auto& shard = state.shards[state.stripe(ns, tokens)];
    std::shared_lock read(shard.mutex);
    detail::Page* tail = nullptr;
    while (tokens.size() >= width) {
        auto* p = shard.find({ns, tail, tokens.first(width)});
        if (!p) break;
        result.ids_.push_back(p->id);
        tail = p;
        tokens = tokens.subspan(width);
    }
    if (tail) {
        result.state_ = state_;
        result.tail_ = tail;
        const auto stamp = state.next_stamp();
        for (auto* p = tail; p; p = p->parent) {
            p->refs.fetch_add(1, std::memory_order_relaxed);
            p->touch(stamp);
        }
    }
    return result;
}

InsertResult PrefixCache::insert(NamespaceId ns, std::span<const Token> tokens,
                                 std::span<const PageId> ids, EntryOptions options) {
    std::vector<Release> events;
    auto result = state_->admit(ns, tokens, ids, options, events);
    for (auto event : events) state_->notify(event);
    return result;
}

std::size_t PrefixCache::expire_before(Tick now_tick) {
    return state_->detach(ReleaseReason::expiration, now_tick);
}

std::size_t PrefixCache::evict(std::size_t count) {
    std::vector<Release> events;
    {
        std::lock_guard guard(state_->policy);
        auto plan = state_->select(std::min(count, state_->pages.size()));
        state_->commit(plan, events);
    }
    for (auto event : events) state_->notify(event);
    return events.size();
}

Stats PrefixCache::stats() const {
    std::lock_guard guard(state_->policy);
    return {state_->pages.size() - state_->retired_count, state_->retired_count, state_->now};
}

std::size_t PrefixCache::tenant_pages(TenantId tenant_id) const {
    std::lock_guard guard(state_->policy);
    const auto it = state_->tenants.find(tenant_id);
    return it == state_->tenants.end() ? 0 : it->second.used;
}

bool PrefixCache::verify_invariants() const { return state_->audit(); }

} // namespace kv_radix
