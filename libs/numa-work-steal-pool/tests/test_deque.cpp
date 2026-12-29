// SPDX-License-Identifier: MIT
#include "check.hpp"
#include "numa_work_steal_pool/chase_lev_deque.hpp"

#include <array>
#include <atomic>
#include <barrier>
#include <cstddef>
#include <stdexcept>
#include <thread>
#include <vector>

using numa::ChaseLevDeque;

static void edges() {
    for (auto n : {0u, 3u, 6u}) {
        try {
            ChaseLevDeque<int> invalid(n);
            CHECK(false);
        } catch (const std::invalid_argument&) {}
    }
    ChaseLevDeque<int> q(4);
    CHECK(q.capacity() == 4);
    for (int round = 0; round < 100; ++round) {
        CHECK(!q.owner_pop_bottom());
        CHECK(!q.thief_steal_top());
        for (int i = 0; i < 4; ++i) {
            CHECK(q.owner_push_bottom(i));
        }
        CHECK(!q.owner_push_bottom(99));
        CHECK(q.owner_pop_bottom() == 3);
        CHECK(q.owner_pop_bottom() == 2);
        CHECK(q.owner_push_bottom(4));
        CHECK(q.thief_steal_top() == 0);
        CHECK(q.thief_steal_top() == 1);
        CHECK(q.owner_pop_bottom() == 4);
        CHECK(!q.owner_pop_bottom());
        CHECK(q.owner_push_bottom(9));
        CHECK(q.thief_steal_top() == 9);
    }
}

static void stress(unsigned count, std::size_t capacity, bool pop_too) {
    ChaseLevDeque<unsigned> q(capacity);
    std::vector<std::atomic<unsigned>> seen(count);
    std::atomic<bool> finished{false};
    std::array<std::thread, 4> thieves;
    std::barrier start(5);

    auto consume = [&](unsigned value) {
        CHECK(value < count);
        CHECK(seen[value].fetch_add(1, std::memory_order_relaxed) == 0);
    };
    for (auto& thief : thieves) {
        thief = std::thread([&] {
            start.arrive_and_wait();
            for (;;) {
                const bool draining = finished.load(std::memory_order_acquire);
                if (auto item = q.thief_steal_top()) {
                    consume(*item);
                } else if (draining) {
                    return;
                } else {
                    std::this_thread::yield();
                }
            }
        });
    }
    start.arrive_and_wait();
    for (unsigned i = 0; i < count; ++i) {
        while (!q.owner_push_bottom(i)) {
            std::this_thread::yield();
        }
        if (pop_too) {
            if (auto item = q.owner_pop_bottom()) {
                consume(*item);
            }
        }
    }
    finished.store(true, std::memory_order_release);
    for (auto& thief : thieves) {
        thief.join();
    }
    CHECK(!q.owner_pop_bottom());
    for (const auto& hits : seen) {
        CHECK(hits.load(std::memory_order_relaxed) == 1);
    }
}

int main() {
    edges();
    stress(500'000, 1024, false);
    stress(50'000, 1, true);
    stress(50'000, 2, true);
}
