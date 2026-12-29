// SPDX-License-Identifier: MIT
#include <adl/task_steal.hpp>
#include "detail.hpp"
#include "dot.hpp"

#include <array>
#include <atomic>
#include <barrier>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace {
using namespace adl;
using U32 = std::uint32_t;
constexpr auto P = Core::performance;
constexpr auto E = Core::efficiency;
constexpr auto max_u32 = std::numeric_limits<U32>::max();
constexpr auto noop = [](std::size_t, Tile) noexcept {};

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "%s:%d check failed: %s\n", __FILE__, __LINE__, #expr); \
    std::abort(); \
} } while (false)

template<class Error, class F>
void throws(F fn) {
    try {
        fn();
    } catch (const Error&) {
        return;
    }
    CHECK(false);
}

void partition() {
    const std::array cores{E, P, P, E};
    Scheduler pool(cores, {.initial_ratio = 2.5, .alpha = 0});
    CHECK(pool.size() == 4);
    const std::array experts{Expert{33}};
    const auto check_split = [&](Policy policy, std::array<U32, 4> widths) {
        pool.dispatch(experts, 2, noop, policy);
        U32 pos = 0, done = 0;
        for (std::size_t i = 0; i < pool.size(); ++i) {
            const auto stats = pool.stats(i);
            CHECK(stats.begin == pos);
            pos += widths[i];
            CHECK(stats.end == pos);
            done += stats.executed;
            if (policy != Policy::weighted_steal) {
                CHECK(stats.executed == widths[i]);
                CHECK(stats.stolen == 0);
            }
        }
        CHECK(pos == 17 && done == 17);
        CHECK(pool.ratio() == 2.5);
    };
    check_split(Policy::weighted_static, {3, 6, 6, 2});
    check_split(Policy::weighted_steal, {3, 6, 6, 2});
    check_split(Policy::uniform_static, {5, 4, 4, 4});

    for (const double ratio : {0.0625, 0.51, 1.0, 1.1, 1.99, 2.0, 3.5, 16.0}) {
        Scheduler s(cores, {.initial_ratio = ratio, .alpha = 0});
        for (U32 n = 0; n < 65; ++n) {
            s.dispatch(std::array{Expert{n}}, 1, noop, Policy::weighted_static);
            U32 pos = 0;
            for (std::size_t i = 0; i < s.size(); ++i) {
                const auto stats = s.stats(i);
                const double ideal = n * (cores[i] == P ? ratio : 1.0) / (2 * ratio + 2);
                CHECK(stats.begin == pos && stats.executed == stats.end - pos);
                CHECK(std::abs(stats.executed - ideal) < 1.000001);
                pos = stats.end;
            }
            CHECK(pos == n);
        }
    }
}

void bounds() {
    Scheduler pool(std::array{P});
    const std::array experts{Expert{0}, Expert{max_u32, max_u32}, Expert{0}, Expert{7, 4}};
    std::array<Tile, 3> seen{};
    pool.dispatch(experts, 1u << 31, [&](std::size_t id, Tile tile) noexcept {
        CHECK(id == 0 && tile.index < seen.size());
        seen[tile.index] = tile;
    });
    CHECK(seen[0].expert == 1 && seen[0].row_begin == 0 && seen[0].row_end == (1u << 31));
    CHECK(seen[1].expert == 1 && seen[1].row_begin == (1u << 31) && seen[1].row_end == max_u32);
    CHECK(seen[2].expert == 3 && seen[2].row_begin == 0 && seen[2].row_end == 7);
    CHECK(pool.stats(0).executed == 3 && pool.stats(0).stolen == 0);
    CHECK(pool.stats(0).work_units == static_cast<double>(max_u32) * max_u32 + 28);
    pool.dispatch(experts, max_u32, noop);
    CHECK(pool.stats(0).executed == 2);
    pool.dispatch({}, 1, noop);
    CHECK(pool.stats(0).executed == 0 && pool.stats(0).busy.count() == 0);
    pool.dispatch(std::array{Expert{0}, Expert{0}}, 9, noop);
    CHECK(pool.stats(0).end == 0);

    detail::RangeDeque q;
    U32 i;
    q.reset(max_u32 - 3, max_u32);
    CHECK(q.steal(i) && i == max_u32 - 1);
    CHECK(q.pop(i) && i == max_u32 - 3);
    CHECK(q.steal(i) && i == max_u32 - 2);
    CHECK(!q.pop(i) && !q.steal(i));
    q.reset(0, 0);
    CHECK(!q.pop(i) && !q.steal(i));
}

void validation() {
    const std::array cores{P, E};
    throws<std::invalid_argument>([] { Scheduler s(std::span<const Core>{}); });
    throws<std::invalid_argument>([] { Scheduler s(std::array{static_cast<Core>(7)}); });
    for (const double v : {-1., 0., 16.1, std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity()}) {
        throws<std::invalid_argument>([&] { Scheduler s(cores, {.initial_ratio = v}); });
        if (v != 0) throws<std::invalid_argument>([&] { Scheduler s(cores, {.alpha = v}); });
    }
    Scheduler s(cores, {.max_experts = 2});
    throws<std::invalid_argument>([&] { s.dispatch({}, 0, noop); });
    throws<std::invalid_argument>([&] { s.dispatch({}, 1, noop, static_cast<Policy>(9)); });
    throws<std::invalid_argument>([&] { s.dispatch(std::array{Expert{2, 0}}, 1, noop); });
    throws<std::length_error>([&] { s.dispatch(std::array<Expert, 3>{}, 1, noop); });
    throws<std::length_error>([&] { s.dispatch(std::array{Expert{max_u32}, Expert{1}}, 1, noop); });
    throws<std::out_of_range>([&] { (void)s.stats(2); });
    s.dispatch(std::array{Expert{31}}, 3, noop);
    CHECK(s.stats(0).executed + s.stats(1).executed == 11);
}

void ema() {
    using detail::update_ratio;
    CHECK(update_ratio(1, .25, {400, 10}, {30, 3}) == 1.75);
    CHECK(update_ratio(2, 1, {1, 10}, {1, 5}) == .5);
    CHECK(update_ratio(3, 1, {100, 1}, {1, 1}) == 16);
    CHECK(update_ratio(3, 1, {1, 1}, {100, 1}) == 1. / 16);
    CHECK(update_ratio(2, 1, {}, {1, 1}) == 2);
    CHECK(update_ratio(2, 1, {1, 1}, {1, 0}) == 2);
    CHECK(update_ratio(2, 0, {1, 2}, {1, 1}) == 2);
    double estimate = 1;
    for (int i = 0; i < 64; ++i) estimate = update_ratio(estimate, .5, {6, 2}, {7, 7});
    CHECK(std::abs(estimate - 3) < 1e-12);

    Scheduler s(std::array{P, E}, {.initial_ratio = 1, .alpha = .25});
    const std::array experts{Expert{128, 4}, Expert{128, 2}};
    s.dispatch(experts, 1, noop, Policy::weighted_static);
    const auto p = s.stats(0), e = s.stats(1);
    CHECK(p.work_units == 512 && e.work_units == 256);
    CHECK(p.busy.count() > 0 && e.busy.count() > 0);
    const double observed = 2.0 * static_cast<double>(e.busy.count()) / static_cast<double>(p.busy.count());
    const double expected = .75 + .25 * std::clamp(observed, .0625, 16.);
    CHECK(std::abs(s.ratio() - expected) < 1e-12);
    s.dispatch(experts, 1, noop, Policy::weighted_steal);
    CHECK(std::abs(s.stats(0).end - 256. * expected / (1 + expected)) <= .50001);
    const auto ratio = s.ratio();
    s.dispatch(experts, 1, noop, Policy::uniform_static);
    CHECK(s.ratio() == ratio);
    s.dispatch(std::array{Expert{1}}, 1, noop);
    CHECK(s.ratio() == ratio);
}

void tail_race() {
    detail::RangeDeque q;
    std::barrier sync(4);
    std::array<std::jthread, 4> threads;
    std::atomic<U32> wins{0};
    for (U32 id = 0; id < 4; ++id) {
        threads[id] = std::jthread([&, id] {
            for (U32 round = 0; round < 2000; ++round) {
                if (id == 0) q.reset(round, round + 1);
                sync.arrive_and_wait();
                U32 tile = 0;
                if (id == 0 ? q.pop(tile) : q.steal(tile)) {
                    CHECK(tile == round);
                    wins.fetch_add(1, std::memory_order_relaxed);
                }
                sync.arrive_and_wait();
                if (id == 0) CHECK(wins.load() == round + 1);
            }
        });
    }
    for (auto& thread : threads) thread.join();
}

void forced_steal() {
    Scheduler pool(std::array{P, E});
    std::barrier sync(2);
    std::atomic<bool> done{false};
    std::array<U32, 29> order{};
    U32 cursor = 0;
    pool.dispatch(std::array{Expert{30}}, 1, [&](std::size_t id, Tile tile) noexcept {
        if (id == 0) {
            CHECK(tile.index == 0);
            sync.arrive_and_wait();
            done.wait(false);
        } else {
            if (cursor == 0) sync.arrive_and_wait();
            CHECK(cursor < order.size());
            order[cursor++] = tile.index;
            if (tile.index == 1) {
                done.store(true);
                done.notify_one();
            }
        }
    });
    CHECK(cursor == order.size());
    CHECK(pool.stats(0).executed == 1 && pool.stats(0).stolen == 0);
    CHECK(pool.stats(1).executed == 29 && pool.stats(1).stolen == 19);
    for (U32 i = 0; i < 10; ++i) CHECK(order[i] == 20 + i);
    for (U32 i = 10; i < order.size(); ++i) CHECK(order[i] == 29 - i);
}

void dispatch_10k() {
    Scheduler s(std::array{P, E, E, P});
    std::mt19937 random(119);
    std::array<Expert, 16> experts{};
    std::array<Tile, 16 * 83> expected{};
    std::array<std::atomic<U32>, 16 * 83> hits{};
    std::uint64_t total = 0, steals = 0;
    for (U32 round = 0; round < 10000; ++round) {
        const U32 count = static_cast<U32>(random() % 16 + 1);
        const U32 height = static_cast<U32>(random() % 16 + 1);
        U32 n = 0, units = 0;
        for (U32 i = 0; i < count; ++i) {
            const U32 rows = static_cast<U32>(random() % 84);
            const U32 cost = static_cast<U32>(random() % 11 + 1);
            experts[i] = {rows, cost};
            units += rows * cost;
            for (U32 row = 0; row < rows; row += height) {
                expected[n] = {n, i, row, std::min(row + height, rows)};
                hits[n++].store(0, std::memory_order_relaxed);
            }
        }
        s.dispatch(std::span(experts).first(count), height, [&](std::size_t id, Tile tile) noexcept {
            CHECK(id < 4 && tile.index < n);
            const auto ref = expected[tile.index];
            CHECK(tile.expert == ref.expert && tile.row_begin == ref.row_begin && tile.row_end == ref.row_end);
            hits[tile.index].fetch_add(1, std::memory_order_relaxed);
        });
        for (U32 i = 0; i < n; ++i) CHECK(hits[i].load(std::memory_order_relaxed) == 1);
        U32 done = 0, offset = 0;
        double work = 0;
        for (std::size_t i = 0; i < s.size(); ++i) {
            const auto stats = s.stats(i);
            CHECK(stats.begin == offset && stats.end >= offset && stats.stolen <= stats.executed);
            offset = stats.end;
            done += stats.executed;
            steals += stats.stolen;
            work += stats.work_units;
        }
        CHECK(offset == n && done == n && work == units);
        CHECK(s.ratio() >= .0625 && s.ratio() <= 16);
        total += n;
    }
    std::printf("10000 dispatches, %llu tiles, %llu steals, 0 missing, 0 duplicate\n",
                static_cast<unsigned long long>(total), static_cast<unsigned long long>(steals));
}

void lifecycle() {
    // Repeated construction, immediate dispatch and teardown, including
    // destruction before newly created threads have necessarily started.
    for (int iteration = 0; iteration < 60; ++iteration) {
        Scheduler s(std::array{E, E, E});
        if (iteration % 2 == 0) continue;
        std::array<std::thread::id, 3> ids{};
        for (int round = 0; round < 10; ++round) {
            s.dispatch(std::array{Expert{3}}, 1, [&](std::size_t id, Tile tile) noexcept {
                CHECK(tile.index == id);
                if (round == 0) ids[id] = std::this_thread::get_id();
                CHECK(ids[id] == std::this_thread::get_id());
            }, Policy::weighted_static);
            CHECK(ids[0] == std::this_thread::get_id() && ids[1] != ids[2]);
            CHECK(s.ratio() == 2);
        }
    }
}

void simd_parity() {
    const auto kernels = example::detect();
    std::printf("fastest supported kernel: %s\n", kernels.name());
    constexpr std::size_t size = 160003;
    std::vector<std::uint8_t> a(size);
    std::vector<std::int8_t> b(size);
    std::mt19937 random(23);
    for (int pattern = 0; pattern < 3; ++pattern) {
        for (std::size_t i = 0; i < size; ++i) {
            a[i] = pattern ? 255 : static_cast<std::uint8_t>(random());
            b[i] = pattern ? (pattern == 1 ? -128 : 127) : static_cast<std::int8_t>(random());
        }
        const auto check = [&](std::size_t n) {
            const auto* x = a.data() + size - n;
            const auto* y = b.data() + size - n;
            std::int64_t exact = 0;
            for (std::size_t i = 0; i < n; ++i) exact += x[i] * y[i];
            const auto expected = static_cast<std::uint32_t>(exact);
            for (const auto dot : {example::scalar, kernels.avx2, kernels.vnni})
                if (dot) CHECK(static_cast<std::uint32_t>(dot(x, y, n)) == expected);
        };
        for (std::size_t n = 0; n < 130; ++n) check(n);
        check(70001);
        check(size);
    }
}

void moe_parity() {
    const std::array experts{Expert{19, 33}, Expert{0, 31}, Expert{72, 191}, Expert{1, 513}};
    std::array<std::uint8_t, 513> x{};
    std::array<std::int8_t, 513> y{};
    std::mt19937 random(301);
    for (auto& value : x) value = static_cast<std::uint8_t>(random());
    for (auto& value : y) value = static_cast<std::int8_t>(random());
    using Output = std::array<std::array<std::int32_t, 72>, experts.size()>;
    Output expected{};
    for (std::size_t i = 0; i < experts.size(); ++i)
        for (U32 row = 0; row < experts[i].rows; ++row)
            expected[i][row] = example::scalar(x.data(), y.data(), experts[i].units_per_row - row % 5);
    const auto dot = example::detect().fastest();
    Scheduler s(std::array{P, P, E, E});
    for (const auto policy : {Policy::uniform_static, Policy::weighted_static, Policy::weighted_steal}) {
        for (U32 height : {1u, 3u, 16u, 100u}) {
            Output output{};
            s.dispatch(experts, height, [&](std::size_t, Tile tile) noexcept {
                const auto i = tile.expert;
                for (U32 row = tile.row_begin; row < tile.row_end; ++row)
                    output[i][row] = dot(x.data(), y.data(), experts[i].units_per_row - row % 5);
            }, policy);
            CHECK(output == expected);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string_view name(argv[1]);
    const std::pair<std::string_view, void(*)()> tests[] = {
        {"partition", partition}, {"bounds", bounds}, {"validation", validation},
        {"ema", ema}, {"tail_race", tail_race}, {"forced_steal", forced_steal},
        {"dispatch_10k", dispatch_10k}, {"lifecycle", lifecycle},
        {"simd_parity", simd_parity}, {"moe_parity", moe_parity}
    };
    for (const auto& [key, test] : tests) {
        if (key == name) {
            test();
            return 0;
        }
    }
    return 2;
}
