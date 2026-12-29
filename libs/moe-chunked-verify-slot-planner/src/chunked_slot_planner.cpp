#include "moe/chunked_slot_planner.hpp"

#include <algorithm>

namespace moe {

DynamicCache::DynamicCache(std::span<Resident> storage) noexcept : entries_(storage) {
    for (Slot s = 0; s < entries_.size(); ++s) {
        entries_[s] = {s, empty_expert};
    }
}

bool DynamicCache::seed(Slot slot, ExpertId expert) noexcept {
    if (slot >= entries_.size() || expert == empty_expert) {
        return false;
    }
    auto target = entries_.end();
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
        if (it->expert == expert) {
            return false;
        }
        if (it->slot == slot) {
            target = it;
        }
    }
    if (target == entries_.end() || target->expert != empty_expert) {
        return false;
    }
    std::move(target + 1, entries_.end(), target);
    entries_.back() = {slot, expert};
    return true;
}

std::span<const Assignment> Plan::wave(std::size_t index) const noexcept {
    if (index >= waves_) {
        return {};
    }
    const auto first = index == 0 ? 0 : fixed_ + index * capacity_;
    const auto end = std::min(fixed_ + hits_ + misses_, fixed_ + (index + 1) * capacity_);
    return {work_.data() + first, end - first};
}

namespace {

// At most 64 distinct keys. Zero marks an unused bucket, other values
// are one-based indices into the dense list in first-occurrence order.
struct Routes {
    std::array<Assignment, max_routes> items;
    std::array<std::uint8_t, 128> buckets{};
    std::size_t count = 0;

    std::uint8_t& lookup(ExpertId id) noexcept {
        auto pos = (id * 2654435769u) >> 25;
        while (buckets[pos] != 0 && items[buckets[pos] - 1].expert != id) {
            pos = (pos + 1) & 127u;
        }
        return buckets[pos];
    }
};

} // namespace

Status plan_layer(const Batch& batch, Placement placement,
                  const DynamicCache& cache, Plan& out) noexcept {
    out.fixed_ = out.hits_ = out.misses_ = out.waves_ = 0;
    out.capacity_ = cache.entries().size();
    if (batch.tokens == 0 || batch.tokens > max_tokens ||
        batch.top_k == 0 || batch.top_k > max_top_k) {
        return Status::invalid_shape;
    }

    Routes routes;
    std::size_t fixed = 0;
    std::size_t bit = 0;
    const auto core = placement.hi_core;
    const auto cpu = placement.cpu_offload;
    for (std::size_t t = 0; t < batch.tokens; ++t) {
        for (std::size_t k = 0; k < batch.top_k; ++k, ++bit) {
            const auto id = batch.expert_ids[t][k];
            auto& index = routes.lookup(id);
            if (index == 0) {
                if (id == empty_expert || (!core.empty() && id >= core.size()) ||
                    (!cpu.empty() && id >= cpu.size())) {
                    return Status::invalid_expert;
                }
                Assignment a{0, no_slot, id, Kind::load};
                if (!cpu.empty() && cpu[id] != 0) {
                    a.kind = Kind::cpu;
                    ++fixed;
                } else if (!core.empty() && core[id] != no_slot) {
                    a.kind = Kind::core;
                    a.slot = core[id];
                    ++fixed;
                }
                routes.items[routes.count++] = a;
                index = static_cast<std::uint8_t>(routes.count);
            }
            routes.items[index - 1].token_k_mask |= std::uint64_t{1} << bit;
        }
    }

    const auto dynamic = routes.count - fixed;
    if (dynamic != 0 && out.capacity_ == 0) {
        return Status::no_dynamic_slots;
    }

    // Reserve every hit before assigning even the first cold load. Empty
    // slots precede occupied slots, and all other victims follow LRU order.
    std::array<Slot, max_routes> victims;
    std::size_t available = 0;
    std::size_t hits = 0;
    for (const auto& resident : cache.entries()) {
        if (hits == dynamic) {
            break;
        }
        if (resident.expert != empty_expert) {
            const auto index = routes.lookup(resident.expert);
            if (index != 0 && routes.items[index - 1].kind == Kind::load) {
                auto& a = routes.items[index - 1];
                a.kind = Kind::hit;
                a.slot = resident.slot;
                ++hits;
                continue;
            }
        }
        if (available < dynamic - hits) {
            victims[available++] = resident.slot;
        }
    }

    // Store fixed assignments, then hits, then cold loads. The first S
    // dynamic assignments use distinct slots. Subsequent waves repeat that
    // slot order, so each reuse is exactly one completed wave later.
    std::size_t next_fixed = 0;
    std::size_t next_hit = fixed;
    std::size_t next_load = fixed + hits;
    for (std::size_t i = 0; i < routes.count; ++i) {
        const auto& a = routes.items[i];
        if (a.kind == Kind::load) {
            out.work_[next_load++] = a;
        } else if (a.kind == Kind::hit) {
            out.work_[next_hit++] = a;
        } else {
            out.work_[next_fixed++] = a;
        }
    }
    for (std::size_t i = hits; i < dynamic; ++i) {
        out.work_[fixed + i].slot = i < out.capacity_
            ? victims[i - hits]
            : out.work_[fixed + i - out.capacity_].slot;
    }
    out.fixed_ = fixed;
    out.hits_ = hits;
    out.misses_ = dynamic - hits;
    out.waves_ = dynamic <= out.capacity_ ? 1 : 1 + (dynamic - 1) / out.capacity_;
    return Status::ok;
}

void DynamicCache::commit(const Plan& plan) noexcept {
    const auto count = plan.hits_ + plan.misses_;
    if (count == 0) {
        return;
    }
    const auto work = std::span{plan.work_}.subspan(plan.fixed_, count);
    std::size_t dst = 0;
    if (count < entries_.size()) {
        // Preserve the relative order of untouched slots. For a cache wider
        // than a batch, fall back to comparing slot IDs directly.
        std::uint64_t touched = 0;
        if (entries_.size() <= max_routes) {
            for (const auto& a : work) {
                touched |= std::uint64_t{1} << a.slot;
            }
        }
        for (const auto& r : entries_) {
            const bool used = entries_.size() <= max_routes
                ? (touched & (std::uint64_t{1} << r.slot)) != 0
                : std::any_of(work.begin(), work.end(),
                              [&](const auto& a) { return a.slot == r.slot; });
            if (!used) {
                entries_[dst++] = r;
            }
        }
    }
    // Only the last S assignments can survive a multi-wave step.
    for (const auto& a : work.last(std::min(count, entries_.size()))) {
        entries_[dst++] = {a.slot, a.expert};
    }
}

} // namespace moe
