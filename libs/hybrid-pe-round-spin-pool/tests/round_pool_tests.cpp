// SPDX-License-Identifier: MIT
#include "hybrid/round_pool.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <ctime>
#include <iostream>
#include <limits>
#include <memory>
#include <string_view>
#include <thread>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#endif

namespace {
using namespace hybrid;
using namespace std::chrono_literals;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)

template<class Fn>
void expect_invalid(Fn&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("expected invalid_argument");
}

void conservation() {
    RoundPool pool(3);
    CHECK(pool.worker_count() == 3);
    CHECK(pool.parked_workers() == 3);
    const auto caller = std::this_thread::get_id();
    std::array<std::atomic<unsigned>, 127> hits{};
    auto repeat = [&] {
        for (unsigned round = 0; round < 10'000; ++round) {
            const std::size_t n = 1 + (round * 53) % hits.size();
            pool.dispatch_sync(n, [&](std::size_t i, std::size_t id) {
                CHECK(i < n && id <= 3);
                CHECK((id == 3) == (std::this_thread::get_id() == caller));
                hits[i].fetch_add(1, std::memory_order_relaxed);
            });
            for (std::size_t i = 0; i < n; ++i) {
                CHECK(hits[i].exchange(0, std::memory_order_relaxed) == 1);
            }
        }
    };
    repeat();
    CHECK(pool.parked_workers() == 3);
    {
        ScopedRoundGuard round(pool);
        repeat();
    }
    CHECK(pool.parked_workers() == 3);
}

void check_idle(const RoundPool& pool) {
    CHECK(pool.parked_workers() == pool.worker_count());
#if defined(__linux__)
    // On Linux std::clock counts CPU time across all threads in this process.
    // Allow plenty of slack for instrumentation but catch even one busy loop.
    const auto before = std::clock();
    std::this_thread::sleep_for(80ms);
    const auto elapsed = std::clock() - before;
    CHECK(before >= 0 && elapsed >= 0);
    const double cpu_ms = 1000.0 * static_cast<double>(elapsed) / CLOCKS_PER_SEC;
    std::cout << "Process CPU time during 80 ms idle: " << cpu_ms << " ms\n";
    CHECK(cpu_ms < 20.0);
#endif
}

void watchdog() {
    PoolOptions options;
    options.watchdog = 50ms;
    options.enable_waitpkg = true;
    RoundPool pool(3, options);
    auto start = std::chrono::steady_clock::now();
    pool.begin_round();
    CHECK(pool.parked_workers() == 0);
    for (int cycle = 0; cycle < 2; ++cycle) {
        const auto deadline = std::chrono::steady_clock::now() + 2s;
        while (pool.parked_workers() < 3 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(1ms);
        }
        CHECK(std::chrono::steady_clock::now() - start >= options.watchdog);
        check_idle(pool);
        std::atomic<unsigned> sum{0};
        start = std::chrono::steady_clock::now();
        pool.dispatch_sync(64, [&](std::size_t) { ++sum; });
        CHECK(sum == 64);
        CHECK(pool.parked_workers() == 0);
    }
    pool.end_round();
    check_idle(pool);

    // Race publication against parking on both sides of a short timeout.
    options.watchdog = 100us;
    RoundPool racing(2, options);
    racing.begin_round();
    std::atomic<unsigned> hits{0};
    for (int i = 0; i < 500; ++i) {
        std::this_thread::sleep_for(std::chrono::microseconds(10 * (i % 11)));
        racing.dispatch_sync(7, [&](std::size_t) { ++hits; });
    }
    CHECK(hits == 3500);
    // Destruction also wakes and joins workers with an unclosed round.
}

void weighted() {
    PoolOptions options;
    options.workers = {{CoreKind::performance}, {CoreKind::efficiency}};
    options.caller_core = CoreKind::efficiency;
    options.p_weight = 3;
    options.e_weight = 1;
    RoundPool pool(2, options);
    std::array<std::atomic<unsigned>, 3> counts{};
    std::atomic<unsigned> tail{0};
    pool.dispatch_sync(400, [&](std::size_t i, std::size_t id) {
        // The first 350 indices are split 210:70:70. Hold the P-worker
        // until the other participants have stolen the entire residual tail.
        if (i == 0) {
            for (auto n = tail.load(); n < 50; n = tail.load()) {
                tail.wait(n);
            }
        }
        if (i < 350) {
            CHECK(id == (i < 210 ? 0u : (i < 280 ? 1u : 2u)));
        } else {
            CHECK(id != 0);
            if (++tail == 50) {
                tail.notify_all();
            }
        }
        ++counts.at(id);
    });
    CHECK(counts[0] == 210);
    CHECK(counts[1] >= 70 && counts[2] >= 70);
    CHECK(counts[1] + counts[2] == 190);

    expect_invalid([&] { RoundPool bad(3, options); });
    options.p_weight = 0;
    expect_invalid([&] { RoundPool bad(2, options); });
    options.p_weight = std::numeric_limits<std::uint32_t>::max();
    expect_invalid([&] { RoundPool bad(2, options); });
    options.p_weight = 2;
    options.watchdog = 0us;
    expect_invalid([&] { RoundPool bad(2, options); });
}

void lifecycle() {
    for (std::size_t iteration = 0; iteration < 200; ++iteration) {
        const auto workers = iteration % 5;
        RoundPool pool(workers);
        if (iteration % 7 == 0) {
            continue;
        }
        pool.end_round();
        std::atomic<unsigned> hits{0};
        pool.begin_round();
        {
            ScopedRoundGuard nested(pool);
            pool.dispatch_sync(31, [&](std::size_t) { ++hits; });
        }
        CHECK(hits == 31);
        CHECK(pool.parked_workers() == 0);
        if (iteration % 2) {
            pool.end_round();
            CHECK(pool.parked_workers() == workers);
        }
    }
}

void ranges() {
    RoundPool pool(3);
    ScopedRoundGuard round(pool);
    std::array<unsigned, 104> hits{};
    pool.parallel_for(4, 103, 8, [&](std::size_t first, std::size_t last) {
        CHECK((first - 4) % 8 == 0);
        CHECK(last - first == (first == 100 ? 3 : 8));
        for (auto i = first; i < last; ++i) {
            ++hits.at(i);
        }
    });
    pool.parallel_for(4, 103, 1, [&, value = std::make_unique<unsigned>(2)](std::size_t i) {
        hits.at(i) += *value;
    });
    for (std::size_t i = 0; i < hits.size(); ++i) {
        CHECK(hits[i] == (i >= 4 && i < 103 ? 3u : 0u));
    }

    constexpr auto max = std::numeric_limits<std::size_t>::max();
    std::atomic<unsigned> n{0};
    pool.parallel_for(max - 10, max, 6, [&](std::size_t) { ++n; });
    pool.parallel_for(2, max, max, [&](std::size_t first, std::size_t last) {
        CHECK(first == 2 && last == max);
        ++n;
    });
    pool.parallel_for(3, 3, 4, [&](std::size_t) { ++n; });
    pool.parallel_for(4, 1, 4, [&](std::size_t) { ++n; });
    pool.dispatch_sync(0, [&](std::size_t) { ++n; });
    CHECK(n == 11);
    expect_invalid([&] { pool.parallel_for(1, 2, 0, [](std::size_t) {}); });
}

void exceptions() {
    RoundPool pool(2);
    for (const auto throwing_id : {0u, 2u, 3u}) {
        std::atomic<unsigned> finished{0};
        try {
            ScopedRoundGuard round(pool);
            pool.dispatch_sync(3, [&](std::size_t, std::size_t id) {
                if (id == throwing_id || throwing_id == 3) {
                    throw 42;
                }
                ++finished;
            });
            CHECK(false);
        } catch (int value) {
            CHECK(value == 42);
        }
        CHECK(finished == (throwing_id == 3 ? 0u : 2u));
        CHECK(pool.parked_workers() == 2);
        pool.dispatch_sync(1, [](std::size_t) {});
    }
}

int current_cpu() {
#if defined(_WIN32)
    return static_cast<int>(GetCurrentProcessorNumber());
#elif defined(__linux__)
    return sched_getcpu();
#else
    return -1;
#endif
}

void affinity() {
    PoolOptions options;
    const auto cpu = current_cpu();
    options.workers = {{CoreKind::performance, cpu},
                       {CoreKind::efficiency, std::numeric_limits<int>::max()}};
    options.e_weight = options.p_weight;
    RoundPool pool(2, options);
    CHECK(!pool.worker_pinned(1));
    CHECK(!pool.worker_pinned(2));
    if (cpu >= 0) {
        CHECK(pool.worker_pinned(0));
        pool.dispatch_sync(3, [&](std::size_t, std::size_t id) {
            if (id == 0) {
                CHECK(current_cpu() == cpu);
            }
        });
    }
}

}  // namespace

int main(int argc, char** argv) {
    struct Test { std::string_view name; void (*run)(); };
    const Test tests[] = {{"conservation", conservation}, {"watchdog", watchdog},
                          {"weighted", weighted}, {"lifecycle", lifecycle},
                          {"ranges", ranges}, {"exceptions", exceptions}, {"affinity", affinity}};
    try {
        for (const auto& test : tests) {
            if (argc == 2 && argv[1] == test.name) {
                test.run();
                return 0;
            }
        }
        std::cerr << "Expected one test suite name\n";
    } catch (const std::exception& error) {
        std::cerr << "Test failed: " << error.what() << '\n';
    }
    return 1;
}
