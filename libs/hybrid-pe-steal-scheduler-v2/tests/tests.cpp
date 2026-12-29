// SPDX-License-Identifier: MIT
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sched.h>
#endif

#include "hybrid/thread_pool.hpp"
#include "platform.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <new>
#include <set>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace audit {
void start();
std::size_t stop();
}

namespace {
using namespace std::chrono_literals;
using hybrid::CoreKind;
using hybrid::IdleState;
using hybrid::ThreadPool;
using hybrid::TopologyConfig;

#define CHECK(condition) do { if (!(condition)) throw std::runtime_error(#condition); } while (false)

template<class Exception, class F>
void expect_throw(F fn) {
    try { fn(); } catch (const Exception&) { return; }
    throw std::runtime_error("expected exception");
}

void live_topology() {
    auto all = TopologyConfig::detect();
    const auto n = all.workers().size();
    CHECK(n != 0);
    const auto reserve = n > 1 ? 1u : 0u;
    ThreadPool pool(TopologyConfig::detect(reserve));
    const auto& layout = pool.topology();
    CHECK(!layout.is_synthetic());
    CHECK(layout.workers().size() + reserve == n);
    CHECK(layout.reserved().size() == reserve);
    std::set<std::pair<std::uint16_t, std::uint32_t>> cpus;
    long double total_rate = 0;
    for (const auto& core : layout.workers()) {
        CHECK(cpus.emplace(core.group, core.cpu).second);
        CHECK(std::isfinite(core.throughput) && core.throughput > 0);
        total_rate += core.throughput;
    }
    for (const auto& core : layout.reserved()) {
        CHECK(core.kind != CoreKind::performance);
        CHECK(cpus.emplace(core.group, core.cpu).second);
        const auto last = std::find_if(all.workers().rbegin(), all.workers().rend(),
            [](const auto& c) { return c.kind != CoreKind::performance; });
        CHECK(last != all.workers().rend());
        CHECK(last->group == core.group && last->cpu == core.cpu);
    }

    pool.begin_round();
    pool.parallel_for_static(layout.workers().size(), [&](std::size_t i, std::size_t worker) {
        CHECK(i == worker);
        const auto& core = layout.workers()[worker];
#ifdef _WIN32
        PROCESSOR_NUMBER current{};
        GetCurrentProcessorNumberEx(&current);
        CHECK(current.Group == core.group && current.Number == core.cpu);
#else
        CHECK(sched_getcpu() == static_cast<int>(core.cpu));
#endif
    });
    constexpr std::size_t items = 65'537;
    pool.parallel_for_weighted(items, [](std::size_t) {}, 64);
    pool.end_round();
    long double cumulative_rate = 0;
    for (std::size_t i = 0; i < layout.workers().size(); ++i) {
        cumulative_rate += layout.workers()[i].throughput;
        const auto stats = pool.stats(i);
        CHECK(stats.pinned);
        const long double ideal = items * cumulative_rate / total_rate;
        CHECK(std::abs(static_cast<long double>(stats.initial_end) - ideal) < 0.500001L);
    }
    std::cout << n << " available cores, " << reserve << " reserved, WAITPKG "
              << pool.uses_waitpkg() << '\n';
}

void classification() {
    using hybrid::detail::Candidate;
    using hybrid::detail::classify;
    std::array input{Candidate{1, 2, 1024, 2000}, Candidate{0, 9, 510, 4000},
                     Candidate{0, 2, 520, 4100}, Candidate{1, 6, 1024, 2000}};
    auto result = classify(input);
    CHECK(result.size() == 4);
    CHECK(result[0].group == 0 && result[0].cpu == 2);
    CHECK(result[0].kind == CoreKind::efficiency && result[1].kind == CoreKind::efficiency);
    CHECK(result[2].kind == CoreKind::performance && result[3].kind == CoreKind::performance);
    input[0].capacity = 0;
    result = classify(input);
    CHECK(result[0].kind == CoreKind::performance && result[2].kind == CoreKind::efficiency);
    for (auto& core : input) core.capacity = 100;
    CHECK(classify(input)[1].kind == CoreKind::performance);
    input[3].frequency = 0;
    for (auto core : classify(input)) CHECK(core.kind == CoreKind::uniform);
    for (auto& core : input) core = {0, core.cpu, 0, 0};
    for (auto core : classify(input)) CHECK(core.kind == CoreKind::uniform);
}

void reservation() {
    ThreadPool pool(TopologyConfig::synthetic(8, 12, 4, 1.8, 1.0));
    const auto& layout = pool.topology();
    CHECK(layout.is_synthetic());
    CHECK(layout.workers().size() == 16 && layout.reserved().size() == 4);
    for (std::size_t id = 0; id < 16; ++id) {
        const auto& core = layout.workers()[id];
        CHECK(core.cpu == id);
        CHECK(core.kind == (id < 8 ? CoreKind::performance : CoreKind::efficiency));
        CHECK(!pool.stats(id).pinned);
    }
    std::array<std::atomic<unsigned>, 20> work{};
    auto record = [&](std::size_t, std::size_t id) {
        CHECK(id < layout.workers().size());
        ++work.at(layout.workers()[id].cpu);
    };
    pool.begin_round();
    pool.parallel_for_static(16, record); // Exercise every worker, even on a one-CPU VM.
    pool.parallel_for_weighted(32'000, record, 8);
    pool.end_round();
    unsigned total = 0;
    for (auto& count : work) total += count.load();
    CHECK(total == 32'016);
    for (std::size_t i = 0; i < 4; ++i) {
        const auto& core = layout.reserved()[i];
        CHECK(core.cpu == 16 + i && core.kind == CoreKind::efficiency);
        CHECK(work.at(core.cpu) == 0);
    }
}

void weighted_split() {
    ThreadPool pool(TopologyConfig::synthetic(8, 12, 4));
    pool.begin_round();
    pool.parallel_for_weighted(2240, [](std::size_t) {}, 7);
    std::size_t cursor = 0;
    std::size_t total = 0;
    for (std::size_t id = 0; id < 16; ++id) {
        auto stats = pool.stats(id);
        CHECK(stats.initial_begin == cursor);
        cursor += id < 8 ? 180 : 100;
        CHECK(stats.initial_end == cursor);
        total += stats.executed;
    }
    CHECK(cursor == 2240 && total == 2240);
    pool.end_round();
}

void skew_steal() {
    ThreadPool pool(TopologyConfig::synthetic(2, 2, 0, 2, 1));
    // The first worker owns [0,200). Hold its first claim until a thief has
    // reached that range. A deadline turns a broken steal path into a failure.
    std::array<std::atomic<unsigned>, 600> visits{};
    std::atomic<bool> helped{false};
    std::atomic<unsigned> observed_steals{0};
    pool.begin_round();
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    pool.parallel_for_weighted(visits.size(), [&](std::size_t i, std::size_t id) {
        ++visits.at(i);
        const unsigned owner = i < 200 ? 0 : i < 400 ? 1 : i < 500 ? 2 : 3;
        if (id != owner) ++observed_steals;
        if (owner == 0) {
            if (id != 0) helped.store(true);
            while (!helped.load() && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::yield();
            }
            CHECK(helped.load());
            std::this_thread::sleep_for(30us);
        }
    }, 3);
    pool.end_round();
    CHECK(helped);
    for (auto& count : visits) CHECK(count == 1);
    std::size_t stolen = 0;
    for (std::size_t id = 0; id < 4; ++id) stolen += pool.stats(id).stolen;
    CHECK(stolen > 0 && stolen == observed_steals);
}

void rounds() {
    ThreadPool pool(TopologyConfig::synthetic(2, 1), {30s, false});
    CHECK(!pool.uses_waitpkg());
    for (std::size_t id = 0; id < 3; ++id) CHECK(pool.stats(id).state == IdleState::parked);
    for (unsigned round = 1; round <= 2; ++round) {
        pool.begin_round();
        std::atomic<unsigned> count{0};
        for (int layer = 0; layer < 40; ++layer) {
            pool.parallel_for_weighted(128, [&](std::size_t) { ++count; }, 4);
        }
        CHECK(count == 40 * 128);
        for (std::size_t id = 0; id < 3; ++id) {
            auto stats = pool.stats(id);
            CHECK(stats.spin_windows == 41 * round);
            CHECK(stats.state == IdleState::spinning);
        }
        const auto start = std::chrono::steady_clock::now();
        pool.end_round();
        CHECK(std::chrono::steady_clock::now() - start < 5s);
        for (std::size_t id = 0; id < 3; ++id) {
            auto stats = pool.stats(id);
            CHECK(stats.state == IdleState::parked && stats.parks == 1 + round);
        }
    }
}

void idle_timeout() {
    ThreadPool pool(TopologyConfig::synthetic(1, 1), {250us, true});
    CHECK(pool.uses_waitpkg() == hybrid::detail::has_waitpkg());
    pool.begin_round();
    const auto deadline = std::chrono::steady_clock::now() + 3s;
    for (std::size_t id = 0; id < 2; ++id) {
        while (pool.stats(id).state != IdleState::parked) {
            CHECK(std::chrono::steady_clock::now() < deadline);
            std::this_thread::sleep_for(100us);
        }
        CHECK(pool.stats(id).parks >= 2);
    }
    std::atomic<unsigned> count{0};
    pool.parallel_for_weighted(19, [&](std::size_t) { ++count; });
    pool.end_round();
    CHECK(count == 19);
    ThreadPool cold(TopologyConfig::synthetic(1, 0), {0us, true});
    cold.begin_round();
    cold.parallel_for_weighted(1, [](std::size_t) {});
    CHECK(cold.stats(0).spin_windows == 0 && cold.stats(0).state == IdleState::parked);
    cold.end_round();
}

void stress() {
    constexpr unsigned callers = 4;
    constexpr unsigned dispatches = 10'000;
    ThreadPool pool(TopologyConfig::synthetic(2, 3, 1), {10us, true});
    std::atomic<unsigned> errors{0};
    std::array<std::thread, callers> producers;
    pool.begin_round();
    for (unsigned id = 0; id < callers; ++id) {
        producers[id] = std::thread([&, id] {
            for (unsigned job = id; job < dispatches; job += callers) {
                std::array<std::atomic<unsigned>, 131> visits{};
                const std::size_t n = 1 + job % visits.size();
                pool.parallel_for_weighted(n, [&](std::size_t i) {
                    if (i >= n) ++errors;
                    else visits[i].fetch_add(1, std::memory_order_relaxed);
                }, 1 + job % 13);
                for (std::size_t i = 0; i < n; ++i) {
                    if (visits[i].load() != 1) ++errors;
                }
            }
        });
    }
    for (auto& producer : producers) producer.join();
    pool.end_round();
    std::cout << dispatches << " dispatches, " << errors.load() << " index errors\n";
    CHECK(errors == 0);
}

void allocations() {
    for (auto spin : {0us, 100us}) {
        ThreadPool pool(TopologyConfig::synthetic(2, 3, 1), {spin, true});
        pool.begin_round();
        std::atomic<unsigned> count{0};
        std::array<unsigned, 128> capture{};
        capture.fill(1);
        audit::start();
        for (unsigned pass = 0; pass < 500; ++pass) {
            pool.parallel_for_weighted(capture.size(), [capture, &count](std::size_t i) {
                count.fetch_add(capture[i], std::memory_order_relaxed);
            }, 1 + pass % 8);
        }
        const auto allocated = audit::stop();
        // Positive control on every worker, outside the measured interval.
        audit::start();
        pool.parallel_for_static(4, [](std::size_t) {
            auto* memory = ::operator new(64, std::align_val_t{64});
            ::operator delete(memory, std::align_val_t{64});
        });
        const auto control = audit::stop();
        pool.end_round();
        CHECK(count == 500 * 128);
        CHECK(allocated == 0);
        CHECK(control == 4);
    }
    std::cout << "1000 dispatches, 0 C++ allocations\n";
}

void boundaries() {
    expect_throw<std::invalid_argument>([] { TopologyConfig::synthetic(0, 0); });
    expect_throw<std::invalid_argument>([] { TopologyConfig::synthetic(2, 1, 2); });
    expect_throw<std::invalid_argument>([] { TopologyConfig::synthetic(0, 2, 2); });
    expect_throw<std::invalid_argument>([] { TopologyConfig::synthetic(1, 2, 0, 0); });
    expect_throw<std::invalid_argument>([] {
        TopologyConfig::synthetic(1, 2, 0, 1, std::numeric_limits<double>::infinity());
    });
    ThreadPool pool(TopologyConfig::synthetic(3, 2));
    auto empty = [](std::size_t) {};
    expect_throw<std::logic_error>([&] { pool.parallel_for_weighted(0, empty); });
    expect_throw<std::logic_error>([&] { pool.end_round(); });
    expect_throw<std::out_of_range>([&] { (void)pool.stats(5); });
    pool.begin_round();
    expect_throw<std::logic_error>([&] { pool.begin_round(); });
    expect_throw<std::invalid_argument>([&] { pool.parallel_for_weighted(1, empty, 0); });
    for (std::size_t n = 0; n <= 50; ++n) {
        std::array<std::atomic<unsigned>, 50> visits{};
        pool.parallel_for_weighted(n, [&](std::size_t i) { ++visits.at(i); },
                                   std::numeric_limits<std::size_t>::max());
        for (std::size_t i = 0; i < visits.size(); ++i) CHECK(visits[i] == (i < n ? 1u : 0u));
        std::size_t previous = 0;
        for (std::size_t id = 0; id < 5; ++id) {
            auto stats = pool.stats(id);
            CHECK(stats.initial_begin == previous && stats.initial_end >= previous);
            previous = stats.initial_end;
        }
        CHECK(previous == n);
    }
    pool.end_round();
}

void recovery() {
    ThreadPool pool(TopologyConfig::synthetic(2, 2));
    pool.begin_round();
    expect_throw<std::runtime_error>([&] {
        pool.parallel_for_weighted(128, [](std::size_t i) {
            if (i % 13 == 0) throw std::runtime_error("callback failed");
        });
    });
    std::array<int, 67> output{};
    pool.parallel_for_static(output.size(), [&](std::size_t i) { output.at(i) = 1; });
    pool.parallel_for_weighted(output.size(), [&](std::size_t i) { ++output.at(i); });
    for (const auto value : output) CHECK(value == 2);
    // Destruction also stops a pool in an open round.
}

} // namespace

int main(int argc, char** argv) {
    struct Test { std::string_view name; void (*run)(); };
    constexpr Test tests[] = {
        {"live_topology", live_topology}, {"classification", classification},
        {"reservation", reservation}, {"weighted_split", weighted_split},
        {"skew_steal", skew_steal}, {"rounds", rounds}, {"idle_timeout", idle_timeout},
        {"stress", stress}, {"allocations", allocations}, {"boundaries", boundaries},
        {"recovery", recovery},
    };
    if (argc > 2) return 2;
    for (auto test : tests) {
        if (argc == 2 && test.name != argv[1]) continue;
        if (argc == 1) std::cout << "Running " << test.name << std::endl;
        try {
            test.run();
            if (argc == 2) return 0;
        } catch (const std::exception& ex) {
            std::cerr << test.name << " failed: " << ex.what() << '\n';
            return 1;
        }
    }
    return argc == 1 ? 0 : 2;
}
