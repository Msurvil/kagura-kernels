#include "graph_tiling/traversal.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace gt = graph_tiling;
namespace {
using u32 = std::uint32_t;
using u64 = std::uint64_t;
constexpr gt::CacheHierarchy cache{};
constexpr u32 seed = 0x51eed;

// Independent fully associative LRU stack. Index zero anchors a circular list.
class Lru {
    struct Node { u32 prev{}, next{}; bool resident{}; };
    std::vector<Node> nodes;
    std::size_t capacity, count = 0;

    void unlink(u32 id) {
        const Node link = nodes[id];
        nodes[link.prev].next = link.next;
        nodes[link.next].prev = link.prev;
        nodes[id].resident = false;
    }

public:
    u64 misses = 0;

    Lru(u32 lines, u64 bytes)
        : nodes(lines + 1), capacity(static_cast<std::size_t>(bytes / cache.line_bytes)) {}

    void touch(u32 line) {
        const u32 id = line + 1;
        if (nodes[id].resident) {
            unlink(id);
        } else {
            ++misses;
            if (count == capacity) unlink(nodes[0].prev);
            else ++count;
        }
        nodes[id] = {0, nodes[0].next, true};
        nodes[nodes[0].next].prev = id;
        nodes[0].next = id;
    }
};

// All benchmark cases use contiguous, line-padded channel vectors. Replay
// one input/weight pair per K line and read/update each output accumulator.
std::array<u64, 3> replay(gt::Conv2D op, const gt::Plan& plan, bool blocked) {
    const auto [h, w, k, n, r, s, sy, sx, element] = op;
    const u32 lanes = cache.line_bytes / element;
    const u32 kl = (k + lanes - 1) / lanes, nl = (n + lanes - 1) / lanes;
    const u32 iw = (w - 1) * sx + s;
    const u32 weights = ((h - 1) * sy + r) * iw * kl;
    const u32 result = weights + n * r * s * kl;
    const u32 total = result + h * w * nl;
    Lru l1(total, cache.bytes[0]), l2(total, cache.bytes[1]), l3(total, cache.bytes[2]);
    const auto touch = [&](u32 line) {
        l1.touch(line);
        l2.touch(line);
        l3.touch(line);
    };
    const auto run = [&](gt::Block block) {
        const auto [a, b] = block;
        for (u32 y = a.h; y < b.h; ++y)
            for (u32 x = a.w; x < b.w; ++x)
                for (u32 o = a.n; o < b.n; ++o) {
                    const u32 out = result + (y * w + x) * nl + o / lanes;
                    touch(out);
                    for (u32 q = a.k / lanes; q * lanes < b.k; ++q)
                        for (u32 i = 0; i < r; ++i)
                            for (u32 j = 0; j < s; ++j) {
                                touch(((y * sy + i) * iw + x * sx + j) * kl + q);
                                touch(weights + ((o * r + i) * s + j) * kl + q);
                            }
                    touch(out);
                }
    };
    if (blocked) gt::for_each_tile(plan, run);
    else run({{}, plan.extent});
    return {l1.misses, l2.misses, l3.misses};
}

double reduction(u64 before, u64 after) {
    return 100.0 * (1.0 - static_cast<double>(after) / static_cast<double>(before));
}

bool verify(gt::Conv2D op, const gt::Plan& plan) {
    if (!plan) return false;
    const auto before = replay(op, plan, false);
    const auto after = replay(op, plan, true);
    bool ok = true;
    for (std::size_t i = 0; i < 3; ++i) {
        const auto& level = plan.levels[i];
        const auto [h, w, n, k] = level.blocked.tile;
        const auto base = level.sequential.line_fills, planned = level.blocked.line_fills;
        std::cout << "L" << i + 1 << " tile " << h << 'x' << w << 'x' << n << 'x' << k
                  << "  model " << base << " -> " << planned
                  << " (" << reduction(base, planned) << "%)"
                  << "  LRU " << before[i] << " -> " << after[i]
                  << " (" << reduction(before[i], after[i]) << "%)\n";
        ok &= before[i] <= base && after[i] <= planned && after[i] <= before[i];
        if (planned < base) ok &= after[i] < before[i];
        if (level.blocked.tile == plan.extent) ok &= after[i] == planned;
    }
    return ok;
}

template<class Op>
void time_solver(const std::array<Op, 64>& corpus) {
    constexpr int rounds = 32;
    u64 checksum = 0;
    const auto start = std::chrono::steady_clock::now();
    for (int pass = 0; pass < rounds; ++pass)
        for (auto op : corpus) {
            const auto plan = gt::solve(op, cache);
            for (const auto& level : plan.levels) checksum += level.blocked.line_fills;
        }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    const double seconds = std::chrono::duration<double>(elapsed).count();
    const double plans = static_cast<double>(rounds * corpus.size());
    std::cout << "solver " << seconds * 1e6 / plans << " us/plan  "
              << plans / seconds << " plans/s  checksum " << checksum << '\n';
}
} // namespace

int main() {
    std::mt19937 rng(seed);
    const auto jitter = [&]() { return static_cast<u32>(rng() % 16); };
    std::array<gt::Matmul, 64> matrices{};
    std::array<gt::Conv2D, 64> convolutions{};
    for (auto& op : matrices) op = {160 + jitter(), 288 + jitter(), 384 + jitter()};
    for (auto& op : convolutions)
        op = {12 + jitter(), 16 + jitter(), 112 + jitter(), 128 + jitter(), 3, 3};

    std::cout << std::fixed << std::setprecision(2) << "seed " << seed << '\n';
    const auto m = matrices.front();
    std::cout << "matmul M,N,K " << m.m << ',' << m.n << ',' << m.k << '\n';
    time_solver(matrices);
    const bool mm = verify({1, m.m, m.k, m.n, 1, 1}, gt::solve(m, cache));
    const auto c = convolutions.front();
    std::cout << "conv OH,OW,OC,IC " << c.height << ',' << c.width << ','
              << c.out_channels << ',' << c.in_channels << " kernel 3x3\n";
    time_solver(convolutions);
    const bool conv = verify(c, gt::solve(c, cache));
    std::cout << "verification " << (mm && conv ? "PASS" : "FAIL") << '\n';
    return mm && conv ? 0 : 1;
}
