#include "wave_split/planner.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>

namespace wave_split::detail {
namespace {

constexpr Index absent = (std::numeric_limits<Index>::max)();

// Keep the first-encounter order in vertices. Table positions never break ties.
Index& lookup(Workspace work, ExpertId expert) noexcept {
    ExpertId hash = (expert ^ (expert >> 16)) * 0x63d83595u;
    hash ^= hash >> 13;
    const auto mask = work.table.size() - 1;
    std::size_t pos = hash & mask;
    while (work.table[pos] != absent && work.vertices[work.table[pos]].group.expert != expert) {
        pos = (pos + 1) & mask;
    }
    return work.table[pos];
}

void collect(Batch batch, Workspace& work, Plan& plan, bool sequential) noexcept {
    work.table = work.table.first(std::bit_ceil(2 * batch.routes.size()));
    std::fill(work.table.begin(), work.table.end(), absent);
    Index count = 0;
    std::size_t route = 0;
    for (std::size_t token = 0; token < batch.tokens; ++token) {
        const auto bit = static_cast<TokenMask>(1u << token);
        for (std::size_t k = 0; k < batch.top_k; ++k, ++route) {
            const auto id = batch.routes[route];
            auto& index = lookup(work, id);
            if (index == absent) {
                index = count++;
                work.vertices[index] = {{id, 0}, false, absent};
            }
            auto& tokens = work.vertices[index].group.tokens;
            const bool fresh = (tokens & bit) == 0;
            if (sequential) {
                work.order[route] = fresh ? index : absent;
            }
            plan.pairs += fresh;
            tokens |= bit;
        }
    }

    work.vertices = work.vertices.first(count);
    for (const auto id : batch.resident) {
        const auto index = lookup(work, id);
        if (index != absent) {
            work.vertices[index].pinned = true;
        }
    }
    std::size_t hits = 0;
    for (const auto& v : work.vertices) {
        if (v.pinned) {
            work.hits[hits++] = v.group;
        }
    }
    plan.resident = work.hits.first(hits);
    plan.cold_experts = count - hits;
}

// Take the longest contiguous prefix that fits. Reserve all retained slots
// before assigning new ones, even when a retained expert occurs late in a wave.
void token_order(Batch batch, std::size_t limit, Workspace work, Plan& plan) noexcept {
    auto occupied = work.occupied.first(limit);
    std::fill(occupied.begin(), occupied.end(), false);
    Index previous = 0;
    Index begin = 0;
    Index end = 0;
    std::size_t waves = 0;
    const auto finish = [&] {
        Index slot = 0;
        std::size_t fetches = 0;
        auto assignments = work.assignments.subspan(begin, end - begin);
        for (auto& a : assignments) {
            if (a.fetch) {
                while (occupied[slot]) {
                    ++slot;
                }
                a.slot = slot++;
                ++fetches;
            }
        }
        work.waves[waves++] = {assignments, fetches};
        plan.fetches += fetches;
        previous = begin;
        begin = end;
        std::fill(occupied.begin(), occupied.end(), false);
    };

    std::size_t route = 0;
    for (std::size_t token = 0; token < batch.tokens; ++token) {
        const auto bit = static_cast<TokenMask>(1u << token);
        for (std::size_t k = 0; k < batch.top_k; ++k, ++route) {
            const Index index = work.order[route];
            if (index == absent || work.vertices[index].pinned) {
                continue;
            }
            auto& v = work.vertices[index];
            const auto last = v.last_assignment;
            if (last != absent && last >= begin) {
                work.assignments[last].tokens |= bit;
                continue;
            }
            if (end - begin == limit) {
                finish();
            }
            const bool keep = last != absent && last >= previous;
            const auto slot = keep ? work.assignments[last].slot : absent;
            if (keep) {
                occupied[slot] = true;
            }
            v.last_assignment = end;
            work.assignments[end++] = {v.group.expert, bit, !keep, slot};
        }
    }
    if (begin != end) {
        finish();
    }
    plan.waves = work.waves.first(waves);
}

std::size_t degree_of(const Vertex& vertex) noexcept {
    return static_cast<std::size_t>(std::popcount(vertex.group.tokens));
}

// Stable counting sort on the degree of each cold expert in the routing graph.
void frequency_order(Workspace work) noexcept {
    std::array<std::size_t, max_tokens + 1> counts{};
    for (const auto& v : work.vertices) {
        if (!v.pinned) {
            ++counts[degree_of(v)];
        }
    }
    std::size_t offset = 0;
    for (std::size_t degree = max_tokens; degree != 0; --degree) {
        const auto count = counts[degree];
        counts[degree] = offset;
        offset += count;
    }
    for (Index i = 0; i < work.vertices.size(); ++i) {
        const auto& v = work.vertices[i];
        if (!v.pinned) {
            work.order[counts[degree_of(v)]++] = i;
        }
    }
}

struct Cover {
    unsigned tokens = 0;
    std::size_t cost = 0;
};

// Completing a subset of tokens costs the size of its remaining expert
// neighborhood. Subset sums let us price every subset without rescanning edges.
Cover best_cover(std::span<const Index> remaining, std::span<const Vertex> vertices,
                 std::size_t limit, std::size_t tokens) noexcept {
    const unsigned states = 1u << tokens;
    std::array<Index, 1u << max_tokens> subsets{};
    unsigned active = 0;
    for (const auto index : remaining) {
        const auto mask = vertices[index].group.tokens;
        ++subsets[mask];
        active |= mask;
    }
    for (unsigned bit = 1; bit < states; bit <<= 1) {
        for (unsigned base = 0; base < states; base += bit * 2) {
            for (unsigned i = base; i < base + bit; ++i) {
                subsets[i + bit] += subsets[i];
            }
        }
    }

    Cover best{};
    for (unsigned set = active; set != 0; set = (set - 1) & active) {
        // Only vertices whose entire neighborhood lies outside set can be skipped.
        const auto cost = remaining.size() - subsets[active ^ set];
        if (cost > limit) {
            continue;
        }
        const int gain = std::popcount(set) - std::popcount(best.tokens);
        if (gain > 0 || (gain == 0 && cost <= best.cost)) {
            best = {set, cost};  // Descending enumeration favors the lowest tied mask.
        }
    }
    return best;
}

// Each expert covers all of its incident edges in one slot. Both packers fill
// every nonfinal wave, so neither the fetch nor the wave lower bound has slack.
void pack(std::size_t tokens, std::size_t limit, bool graph, Workspace work, Plan& plan) noexcept {
    frequency_order(work);
    auto remaining = work.order.first(plan.cold_experts);
    std::size_t waves = 0;
    std::size_t cursor = 0;
    while (!remaining.empty()) {
        const auto size = (std::min)(limit, remaining.size());
        const auto cover = graph && size < remaining.size()
            ? best_cover(remaining, work.vertices, size, tokens) : Cover{};
        auto fill = size - cover.cost;
        const auto begin = cursor;
        std::size_t deferred = 0;
        const auto candidates = cover.tokens ? remaining : remaining.first(size);
        for (const auto index : candidates) {
            const auto group = work.vertices[index].group;
            if ((group.tokens & cover.tokens) == 0) {
                if (fill == 0) {
                    remaining[deferred++] = index;
                    continue;
                }
                --fill;
            }
            const auto slot = static_cast<Index>(cursor - begin);
            work.assignments[cursor++] = {group.expert, group.tokens, true, slot};
        }
        work.waves[waves++] = {work.assignments.subspan(begin, size), size};
        remaining = cover.tokens ? remaining.first(deferred) : remaining.subspan(size);
    }
    plan.waves = work.waves.first(waves);
    plan.fetches = cursor;
}

}  // namespace

Plan split(Batch batch, std::size_t slots, Algorithm algorithm, Workspace work) noexcept {
    if (algorithm != Algorithm::token_order && algorithm != Algorithm::frequency &&
        algorithm != Algorithm::set_cover) {
        return {Status::invalid_algorithm};
    }
    Plan plan{Status::ok};
    collect(batch, work, plan, algorithm == Algorithm::token_order);
    if (plan.cold_experts != 0) {
        const auto limit = (std::min)(slots, plan.cold_experts);
        if (algorithm == Algorithm::token_order) {
            token_order(batch, limit, work, plan);
        } else {
            pack(batch.tokens, limit, algorithm == Algorithm::set_cover, work, plan);
        }
    }
    return plan;
}

}  // namespace wave_split::detail
