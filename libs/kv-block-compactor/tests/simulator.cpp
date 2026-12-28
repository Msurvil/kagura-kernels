// SPDX-License-Identifier: MIT
#include "check.hpp"

#include <chrono>
#include <iostream>
#include <numeric>
#include <random>

namespace {

using namespace test;

constexpr unsigned seed = 0xC0FFEE;
constexpr std::size_t iterations = 20'000;
std::mt19937 rng(seed);

std::size_t draw(std::size_t bound) {
    return rng() % bound;
}

Pool random_pool(std::size_t iteration, std::vector<BlockId>& ids) {
    const auto n = 1 + draw(40);
    const auto used = iteration % 4 == 0 ? n : draw(n + 1);
    ids.resize(n);
    std::iota(ids.begin(), ids.end(), BlockId{0});
    std::shuffle(ids.begin(), ids.end(), rng);
    Pool pool;
    pool.blocks.resize(n);
    pool.sequences.resize(1 + draw(6));
    for (std::size_t i = 0; i < used; ++i) {
        pool.sequences[draw(pool.sequences.size())].push_back(ids[i]);
    }
    if (used) {
        for (auto& seq : pool.sequences) {
            const auto prefix = draw(std::min<std::size_t>(used, 4) + 1);
            seq.insert(seq.begin(), ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(prefix));
            if (draw(3) == 0) {
                seq.push_back(ids[draw(used)]);
            }
        }
    }
    for (auto& block : pool.blocks) {
        block.pinned = draw(24) == 0;
        block.immutable = draw(24) == 0;
    }
    return pool;
}

Pool mapped(Pool pool, const std::vector<BlockId>& dest) {
    for (auto& seq : pool.sequences) {
        for (auto& id : seq) {
            id = dest.at(id);
        }
    }
    return pool;
}

// Count connected components by merging undirected endpoints. In an
// injective placement, each nontrivial edge costs one transfer. An edge
// joining two already connected endpoints closes a cycle and costs one more.
std::size_t minimum_copies(const std::vector<BlockId>& dest) {
    std::vector<BlockId> labels(dest.size());
    std::iota(labels.begin(), labels.end(), BlockId{0});
    std::size_t minimum = 0;
    for (BlockId src = 0; src < dest.size(); ++src) {
        if (src == dest[src]) {
            continue;
        }
        ++minimum;
        const auto a = labels[src];
        const auto b = labels[dest[src]];
        if (a == b) {
            ++minimum;
        } else {
            std::replace(labels.begin(), labels.end(), b, a);
        }
    }
    return minimum;
}

struct Totals {
    std::size_t copies{}, cycles{}, steps{}, cow{};
};

void verify_state(std::size_t iteration, Totals& totals) {
    std::vector<BlockId> ids;
    const auto initial = random_pool(iteration, ids);
    const auto n = ids.size();
    const auto limit = 1 + draw(7);
    const auto budget = iteration % 5 == 0 ? unlimited : limit;
    std::vector<std::size_t> counts(n);
    for (const auto& seq : initial.sequences) {
        for (auto id : seq) {
            ++counts[id];
        }
    }

    std::vector<BlockId> holes, movable, destinations;
    std::optional<BlockId> last;
    BlockId first_target = 0;
    for (BlockId i = 0; i < n; ++i) {
        if (initial.blocks[i].reserved()) {
            first_target = i + 1;
        } else {
            destinations.push_back(i);
            (counts[i] ? movable : holes).push_back(i);
        }
        if (counts[i] || initial.blocks[i].reserved()) {
            last = i;
        }
    }
    const auto stats = analyze(initial);
    CHECK(stats.refcounts == counts && stats.high_watermark == last);
    CHECK(stats.free_blocks == holes.size());
    CHECK(stats.reclaimable_tail_blocks == (last ? n - 1 - *last : n));
    std::vector<BlockId> expanded;
    for (auto [begin, length] : stats.free_spans) {
        for (BlockId i = 0; i < length; ++i) {
            expanded.push_back(begin + i);
        }
    }
    CHECK(expanded == holes);

    // Fill the smallest feasible prefix, sometimes leaving additional slack.
    first_target = std::max(first_target, n - holes.size());
    const BlockId target = first_target + draw(n - first_target + 1);
    std::vector<BlockId> dest(n);
    std::iota(dest.begin(), dest.end(), BlockId{0});
    std::size_t displaced = 0;
    for (auto it = movable.rbegin(); it != movable.rend() && *it >= target; ++it) {
        dest[*it] = holes.at(displaced++);
    }
    const auto compact = plan_compaction(initial, target, budget);
    CHECK(compact.copy_count() == displaced && !compact.scratch);
    const auto after = execute(initial, compact, mapped(initial, dest), budget);
    CHECK(analyze(after.pool).reclaimable_tail_blocks >= n - target);
    totals.copies += displaced;
    totals.steps += compact.steps.size();

    // Force some pure permutations as well as arbitrary placements in holes.
    if (iteration % 3 == 0) {
        destinations = movable;
    }
    std::shuffle(destinations.begin(), destinations.end(), rng);
    std::vector<Relocation> moves;
    std::iota(dest.begin(), dest.end(), BlockId{0});
    std::size_t displaced_remap = 0;
    for (std::size_t i = 0; i < movable.size(); ++i) {
        const auto src = movable[i];
        dest[src] = destinations[i];
        displaced_remap += src != dest[src];
        if (src != dest[src] || draw(2)) {
            moves.push_back({src, dest[src]});
        }
    }
    std::shuffle(moves.begin(), moves.end(), rng);
    const auto remap = plan_remap(initial, moves, budget);
    const auto minimum = minimum_copies(dest);
    CHECK(remap.copy_count() == minimum);
    CHECK(remap.scratch.has_value() == (minimum > displaced_remap));
    if (remap.scratch) {
        CHECK((*remap.scratch == n) == holes.empty());
    }
    execute(initial, remap, mapped(initial, dest), budget);
    totals.cycles += minimum - displaced_remap;
    totals.copies += minimum;
    totals.steps += remap.steps.size();

    const auto seq = draw(initial.sequences.size());
    if (initial.sequences[seq].empty()) {
        return;
    }
    const auto idx = draw(initial.sequences[seq].size());
    const auto id = initial.sequences[seq][idx];
    const bool detach = counts[id] > 1 || initial.blocks[id].immutable;
    if (detach && (holes.empty() || initial.blocks[id].pinned)) {
        return; // Exhaustion and pin errors are exercised in the unit suite.
    }
    auto expected = initial;
    if (detach) {
        expected.sequences[seq][idx] = holes.front();
    }
    const auto write = plan_write(initial, seq, idx);
    CHECK(write.copy_count() == static_cast<std::size_t>(detach));
    auto writer = execute(initial, write, expected, 1);
    writer.bytes[writer.pool.sequences[seq][idx]][0] ^= 0xff;
    for (std::size_t s = 0; s < initial.sequences.size(); ++s) {
        for (std::size_t i = 0; i < initial.sequences[s].size(); ++i) {
            CHECK((writer.read(s, i) != page(initial.sequences[s][i])) == (s == seq && i == idx));
        }
    }
    totals.cow += write.copy_count();
    totals.copies += write.copy_count();
    totals.steps += write.steps.size();
}

} // namespace

int main() {
    const auto start = std::chrono::steady_clock::now();
    Totals totals;
    std::size_t iteration = 0;
    try {
        for (; iteration < iterations; ++iteration) {
            verify_state(iteration, totals);
        }
        CHECK(totals.cycles && totals.cow);
    } catch (const std::exception& e) {
        std::cerr << "seed=" << seed << " state=" << iteration << " " << e.what() << '\n';
        return 1;
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    std::cout << "seed=" << seed << " states=" << iterations << " copies=" << totals.copies
              << " cycles=" << totals.cycles << " CoW=" << totals.cow << " steps=" << totals.steps
              << " seconds=" << elapsed.count() << '\n';
}
