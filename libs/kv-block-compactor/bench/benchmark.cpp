// SPDX-License-Identifier: MIT
#include <kv_block_compactor/compactor.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>

namespace {

using namespace kvbc;
using Clock = std::chrono::steady_clock;
using Microseconds = std::chrono::duration<double, std::micro>;

constexpr std::size_t samples = 101;
constexpr std::size_t warmups = 8;

Pool make_pool(std::size_t n, std::size_t sequences, std::span<const BlockId> live) {
    Pool pool;
    pool.blocks.resize(n);
    pool.sequences.resize(sequences);
    // Groups of eight sequences share eight prefix pages each.
    std::size_t cursor = 0;
    for (std::size_t group = 0; group < sequences; group += 8) {
        for (std::size_t i = 0; i < 8; ++i) {
            for (std::size_t j = 0; j < 8; ++j) {
                pool.sequences[group + i].push_back(live[cursor]);
            }
            ++cursor;
        }
    }
    for (std::size_t s = 0; cursor < live.size(); ++cursor, ++s) {
        pool.sequences[s % sequences].push_back(live[cursor]);
    }
    return pool;
}

template<class Planner>
void measure(std::string_view kind, const Pool& pool, int occupancy, std::size_t minimum,
             Planner planner) {
    std::array<double, samples> times{};
    std::size_t copies = 0;
    for (std::size_t i = 0; i < samples + warmups; ++i) {
        const auto start = Clock::now();
        const auto plan = planner();
        const auto end = Clock::now();
        copies = plan.copy_count();
        if (copies != minimum) {
            throw std::runtime_error("non-minimal plan");
        }
        if (i >= warmups) {
            times[i - warmups] = Microseconds(end - start).count();
        }
    }
    std::sort(times.begin(), times.end());
    std::cout << std::fixed << std::setprecision(2)
              << kind << '\t' << pool.blocks.size() << '\t' << pool.sequences.size() << '\t'
              << occupancy << "%\t" << times[samples / 2] << '\t' << times[95 * samples / 100]
              << '\t' << copies << '\t' << minimum << '\t'
              << static_cast<double>(minimum) / static_cast<double>(copies) * 100 << "%\n";
}

} // namespace

int main() {
    std::mt19937 rng(42);
    std::cout << "type\tblocks\tseqs\tused\tp50_us\tp95_us\tcopies\tminimum\tefficiency\n";
    for (std::size_t n = 4096; n <= 32768; n *= 2) {
        std::vector<BlockId> ids(n);
        std::iota(ids.begin(), ids.end(), BlockId{0});
        std::shuffle(ids.begin(), ids.end(), rng);
        for (const auto occupancy : {30, 60, 90}) {
            const auto target = n * static_cast<std::size_t>(occupancy) / 100;
            const auto live = std::span{ids}.first(target);
            const auto pool = make_pool(n, n / 128, live);
            const auto displaced = std::count_if(live.begin(), live.end(),
                                                 [target](auto id) { return id >= target; });
            measure("tail", pool, occupancy, static_cast<std::size_t>(displaced),
                    [&] { return plan_compaction(pool, target); });
            if (occupancy == 90) {
                std::vector<Relocation> rotation;
                rotation.reserve(target);
                for (std::size_t i = 0; i < target; ++i) {
                    rotation.push_back({live[i], live[(i + 1) % target]});
                }
                measure("cycle", pool, occupancy, target + 1,
                        [&] { return plan_remap(pool, rotation); });
            }
        }
    }
}
