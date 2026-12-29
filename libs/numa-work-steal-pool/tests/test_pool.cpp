// SPDX-License-Identifier: MIT
#include "check.hpp"
#include "numa_work_steal_pool/work_steal_pool.hpp"

#include <array>
#include <atomic>
#include <barrier>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

using numa::WorkStealPool;
using Index = std::size_t;
constexpr auto identity = [](Index i) { return i; };
constexpr auto sum = std::plus<>{};

static void edges() {
    WorkStealPool pool(2, 0);
    CHECK(pool.worker_count() == 2);
    pool.parallel_for(7, 7, 1, [](Index) { CHECK(false); });
    pool.parallel_for(8, 7, 1, [](Index) { CHECK(false); });
    CHECK(pool.parallel_reduce(7, 7, 2, 42u, [](Index) { CHECK(false); return 0u; }, sum) == 42);
    CHECK(pool.parallel_reduce(7, 8, 99, Index{5}, identity, sum) == 12);
    int calls = 0;
    pool.parallel_for(15, 16, 1, [&](Index i) { CHECK(i == 15); ++calls; });
    CHECK(calls == 1);
    try {
        pool.parallel_for(0, 1, 0, [](Index) {});
        CHECK(false);
    } catch (const std::invalid_argument&) {}
    try {
        (void)pool.parallel_reduce(0, 1, 0, Index{0}, identity, sum);
        CHECK(false);
    } catch (const std::invalid_argument&) {}

    constexpr auto limit = std::numeric_limits<Index>::max();
    CHECK(pool.parallel_reduce(limit - 13, limit, 2, Index{0},
                               [](Index i) { return limit - i; }, sum) == 91);
    std::array<std::atomic<unsigned>, 5> hits{};
    pool.parallel_for(3, 21, 4, [&](Index lo, Index hi) {
        CHECK(lo >= 3 && lo < 21 && (lo - 3) % 4 == 0);
        CHECK(hi == (lo == 19 ? 21 : lo + 4));
        ++hits[(lo - 3) / 4];
    });
    for (const auto& hit : hits) {
        CHECK(hit == 1);
    }
    CHECK(pool.parallel_reduce(3, 21, 4, Index{7},
                               [](Index lo, Index hi) { return hi - lo; }, sum) == 25);
}

static void nested(Index workers, Index capacity) {
    WorkStealPool pool(workers, 64, capacity);
    constexpr Index rows = 37, cols = 73;
    for (int repeat = 0; repeat < 12; ++repeat) {
        std::vector<std::atomic<unsigned>> hits(rows * cols);
        std::array<Index, rows> totals{};
        pool.parallel_for(0, rows, 2, [&](Index row) {
            pool.parallel_for(0, cols, 3, [&](Index col) { ++hits[row * cols + col]; });
            totals[row] = pool.parallel_reduce(0, cols, 4, row, identity, sum);
        });
        for (const auto& hit : hits) {
            CHECK(hit == 1);
        }
        for (Index row = 0; row < rows; ++row) {
            CHECK(totals[row] == row + cols * (cols - 1) / 2);
        }
        const auto total = pool.parallel_reduce(0, rows, 1, Index{9}, [&](Index row) {
            return pool.parallel_reduce(0, cols, 5, Index{0},
                                        [offset = row * cols](Index col) { return offset + col; }, sum);
        }, sum);
        CHECK(total == 9 + rows * cols * (rows * cols - 1) / 2);
    }
}

static void deterministic() {
    const auto mapped = [](Index i) {
        constexpr double values[]{1e20, 0.25, -1e20, 1.0, -2.5};
        return values[i % 5];
    };
    auto bits = [&](WorkStealPool& pool) {
        return std::bit_cast<std::uint64_t>(
            pool.parallel_reduce(2, 8191, 7, 3.5, mapped, sum));
    };
    WorkStealPool serial(0);
    const auto expected = bits(serial);
    for (auto capacity : {1u, 256u}) {
        WorkStealPool pool(3, 0, capacity);
        for (int i = 0; i < 20; ++i) {
            CHECK(bits(pool) == expected);
        }
        // Deliberately order sensitive, with a non-identity seed.
        CHECK(pool.parallel_reduce(1, 5, 1, Index{9}, identity,
                                   [](Index a, Index b) { return a * 100 + b; })
              == 9 * 100 + (102 * 100 + 304));
    }
}

static void caller_steals() {
    // The worker holds tile 2 until the caller takes tile 3 off its queue.
    WorkStealPool pool(1, 0);
    const auto caller = std::this_thread::get_id();
    std::atomic<bool> in_worker{false}, helped{false};
    pool.parallel_for(0, 4, 1, [&](Index i) {
        if (i == 0) {
            CHECK(std::this_thread::get_id() == caller);
            in_worker.wait(false);
        } else if (i == 2) {
            CHECK(std::this_thread::get_id() != caller);
            in_worker.store(true);
            in_worker.notify_one();
            helped.wait(false);
        } else if (i == 3) {
            CHECK(std::this_thread::get_id() == caller);
            helped.store(true);
            helped.notify_one();
        }
    });
    CHECK(helped);
}

static void exceptions() {
    WorkStealPool pool(2, 8);
    // Force an exception on a thief, then reuse the same pool.
    const auto caller = std::this_thread::get_id();
    std::atomic<bool> stolen{false};
    try {
        pool.parallel_for(0, 2, 1, [&](Index i) {
            if (i == 0) {
                stolen.wait(false);
            } else {
                CHECK(std::this_thread::get_id() != caller);
                stolen.store(true);
                stolen.notify_one();
                throw std::runtime_error("worker error");
            }
        });
        CHECK(false);
    } catch (const std::runtime_error&) {}
    for (Index bad : {0u, 1u}) {
        std::atomic<int> finished{0};
        try {
            pool.parallel_for(0, 2, 1, [&](Index i) {
                if (i == bad) {
                    throw std::runtime_error("kernel error");
                }
                ++finished;
            });
            CHECK(false);
        } catch (const std::runtime_error&) {}
        CHECK(finished == 1);
    }
    try {
        (void)pool.parallel_reduce(0, 256, 1, Index{0}, [](Index i) {
            if (i == 133) {
                throw std::runtime_error("map error");
            }
            return i;
        }, sum);
        CHECK(false);
    } catch (const std::runtime_error&) {}
    CHECK(pool.parallel_reduce(1, 101, 1, Index{0}, identity, sum) == 5050);
}

static void concurrent_callers() {
    WorkStealPool pool(2, 0);
    std::barrier start(4);
    std::array<std::thread, 4> callers;
    for (auto& thread : callers) {
        thread = std::thread([&] {
            start.arrive_and_wait();
            for (Index i = 0; i < 60; ++i) {
                CHECK(pool.parallel_reduce(0, 1001, 3, i, identity, sum) == i + 500500);
            }
        });
    }
    for (auto& thread : callers) {
        thread.join();
    }
}

static void lifecycle() {
    for (Index i = 0; i < 100; ++i) {
        WorkStealPool pool(i % 4, i % 2 == 0 ? 0 : 32);
        if (i % 5) {
            CHECK(pool.parallel_reduce(0, 301, 1, Index{0}, identity, sum) == 45150);
        }
    }
}

int main() {
    edges();
    caller_steals();
    nested(0, 1);
    nested(1, 1);
    nested(3, 256);
    deterministic();
    exceptions();
    concurrent_callers();
    lifecycle();
}
