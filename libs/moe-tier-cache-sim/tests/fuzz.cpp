// SPDX-License-Identifier: MIT
#include "moe_cache/cache.hpp"
#include "test.hpp"

#include <array>
#include <random>
#include <vector>

namespace {
using namespace moe_cache;
using Index = std::size_t;
constexpr Index limit = 48;

void exercise(Policy policy, Index n, Budget capacity, std::mt19937_64& rng) {
    std::vector<Count> frequencies(n);
    for (auto& count : frequencies) count = rng() % 11;
    LayerCache cache(n, capacity, policy, frequencies);
    LayerCache replay(n, capacity, policy, frequencies);
    CHECK(cache.capacity() == capacity);
    CHECK(cache.valid());

    std::array<Location, limit> before{};
    std::array<Expert, 2 * limit> ids{};
    for (Index step = 0; step < 320; ++step) {
        Index length = n ? static_cast<Index>(rng() % (2 * n + 1)) : 0;
        if (step % 4 == 0) length = n ? 1 : 0;
        if (step % 19 == 0) length = 0;
        Batch expected;
        std::array<bool, limit> routed{};
        for (Index i = 0; i < length; ++i) {
            const auto id = static_cast<Index>(rng() % n);
            ids[i] = id;
            if (routed[id]) continue;
            routed[id] = true;
            switch (before[id].tier) {
            case Tier::vram: ++expected.vram; break;
            case Tier::ram: ++expected.ram; break;
            case Tier::nvme: ++expected.nvme; break;
            }
        }
        const std::span<const Expert> route(ids.data(), length);
        CHECK(cache.access(route) == expected);
        CHECK(replay.access(route) == expected);
        CHECK(cache.valid());
        Budget occupied;
        std::array<bool, limit> hot{}, warm{};
        for (Index id = 0; id < n; ++id) {
            const auto after = cache.locate(id);
            CHECK(after == replay.locate(id));
            if (length == 0) CHECK(before[id] == after);
            if (routed[id] && before[id].tier == Tier::vram) CHECK(before[id] == after);
            if (routed[id] && before[id].tier == Tier::ram) {
                CHECK(after.tier == Tier::vram || before[id] == after);
            }
            if (after.tier == Tier::vram) {
                CHECK(after.slot < capacity.vram && !hot[after.slot]);
                hot[after.slot] = true;
                ++occupied.vram;
            } else if (after.tier == Tier::ram) {
                CHECK(after.slot < capacity.ram && !warm[after.slot]);
                warm[after.slot] = true;
                ++occupied.ram;
            } else {
                CHECK(after.slot == no_slot);
            }
            before[id] = after;
        }
        CHECK(occupied == cache.used());
        CHECK(occupied.vram <= capacity.vram && occupied.ram <= capacity.ram);
    }
}
} // namespace

int main() {
    constexpr Index cases = 128;
    for (auto policy : policies) {
        std::mt19937_64 rng(238475);
        for (Index i = 0; i < cases; ++i) {
            const auto n = static_cast<Index>(rng() % (limit + 1));
            const auto hot = static_cast<Index>(rng() % (n + 1));
            const auto warm = static_cast<Index>(rng() % (n - hot + 1));
            Budget capacity{hot, warm};
            if (i % 8 == 0) capacity = {0, 0};
            if (i % 8 == 1) capacity = {n, 0};
            if (i % 8 == 2) capacity = {0, n};
            if (i % 8 == 3) capacity = {hot, n - hot};
            exercise(policy, n, capacity, rng);
        }
        std::cout << name(policy) << " passed " << cases * 320 << " batches\n";
    }
}
