// SPDX-License-Identifier: MIT
#include "check.hpp"
#include "workload.hpp"
#include <adl/affinity.hpp>

#include <algorithm>
#include <exception>
#include <iostream>
#include <latch>
#include <random>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>

#if defined(__linux__)
void sysfs_groups();
void sysfs_invalid();
void sysfs_partial();
#endif

namespace {
using namespace adl;

static_assert(!std::is_copy_constructible_v<affinity_guard>);
static_assert(!std::is_move_constructible_v<affinity_guard>);
static_assert(std::is_nothrow_destructible_v<affinity_guard>);
static_assert(std::is_nothrow_constructible_v<affinity_guard, const cpu_mask&>);
static_assert(noexcept(std::declval<const topology&>().plan(4)));

topology desktop() {
    std::vector<core> cores;
    for (unsigned i = 0; i < 16; i += 2) cores.push_back({{i, i + 1}, 1});
    for (unsigned i = 16; i < 28; ++i) cores.push_back({{i}, 0});
    return topology(std::move(cores));
}

void hybrid_8p12e() {
    const auto t = desktop();
    CHECK(t.cores().size() == 20);
    CHECK(t.efficiency_cores() == 12);
    for (unsigned i = 0; i < 20; ++i)
        CHECK(t.kind(i) == (i < 8 ? core_kind::performance : core_kind::efficiency));
    const auto plan = t.plan(4);
    CHECK(plan.reserved_cores == 4);
    CHECK(plan.workers.count() == 24);
    CHECK(plan.reserved == cpu_mask{24, 25, 26, 27});
    for (unsigned i = 0; i < 24; ++i) CHECK(plan.workers.contains(i));
    CHECK((plan.reserved & plan.workers).empty());
}

void sparse_smt() {
    const topology t({{{8191, 64}, 100}, {{101, 68}, 100}, {{1024, 0}, 100},
                      {{8000}, 1024}, {{65}, 100}, {{9, 8}, 1024}});
    CHECK(t.cores()[0].cpus == std::vector<unsigned>{0, 1024});
    CHECK(t.kind(1) == core_kind::performance);
    const auto plan = t.plan(2);
    CHECK(plan.reserved_cores == 2);
    CHECK(plan.reserved == cpu_mask{65, 68, 101});
    CHECK(plan.workers == cpu_mask{0, 8, 9, 64, 1024, 8000, 8191});
    CHECK(t.plan(3).reserved == cpu_mask{64, 65, 68, 101, 8191});
}

void reserve_bounds() {
    const auto t = desktop();
    const auto none = t.plan(0);
    CHECK(none.workers == t.available());
    CHECK(none.reserved.empty() && none.reserved_cores == 0);
    const auto all = t.plan(std::numeric_limits<std::size_t>::max());
    CHECK(all.reserved_cores == 12);
    CHECK(all.workers.count() == 16);
    CHECK(all.reserved.count() == 12);
    CHECK(t.plan(12).reserved == all.reserved);
    CHECK(t.plan(1).reserved == cpu_mask{27});
}

void check_unclassified(const topology& t) {
    CHECK(t.efficiency_cores() == 0);
    CHECK(t.plan(99).workers == t.available());
    CHECK(t.plan(99).reserved.empty());
    for (std::size_t i = 0; i < t.cores().size(); ++i) CHECK(t.kind(i) == core_kind::unknown);
}

void uniform_capacity() {
    check_unclassified(topology({{{0}, 0}, {{1}, 0}}));
    check_unclassified(topology({{{63, 127}, 1024}}));
    check_unclassified(topology({{{2}, std::nullopt}}));
}

void incomplete_capacity() {
    check_unclassified(topology({{{0}, 1024}, {{2}, std::nullopt}, {{1}, 512}}));
    check_unclassified(topology({{{2}, {}}, {{7}, {}}}));
}

void multiple_tiers() {
    const topology t({{{9}, 400}, {{1}, 1024}, {{20}, 768}, {{0}, 400}});
    CHECK(t.kind(0) == core_kind::efficiency);
    CHECK(t.kind(1) == core_kind::performance);
    CHECK(t.kind(3) == core_kind::unknown);
    CHECK(t.plan(1).reserved == cpu_mask{9});
    CHECK(t.plan(20).workers == cpu_mask{1, 20});
}

void invalid_topology() {
    expect_error<std::invalid_argument>([] { topology t({}); });
    expect_error<std::invalid_argument>([] { topology t({{{}, 1}}); });
    expect_error<std::invalid_argument>([] { topology t({{{1, 1}, 12}}); });
    expect_error<std::invalid_argument>([] { topology t({{{1, 4}, 12}, {{4}, 2}}); });
    expect_error<std::out_of_range>([] { topology t({{{cpu_mask::limit}, 12}}); });
    expect_error<std::out_of_range>([] { (void)desktop().kind(20); });
}

void mask_limits() {
    constexpr cpu_mask edges{0, 31, 32, 63, 64, 127, 1023, 1024, 8191};
    static_assert(edges.count() == 9 && edges.contains(8191) && !edges.contains(8192));
    static_assert((edges & cpu_mask{1, 32, 1024}) == cpu_mask{32, 1024});
    cpu_mask full;
    for (unsigned i = 0; i < cpu_mask::limit; ++i) full.set(i);
    CHECK((edges & full) == edges);
    CHECK(full.count() == cpu_mask::limit);
    for (unsigned i = 0; i < cpu_mask::limit; ++i) full.set(i, false);
    CHECK(full.empty());
    CHECK(!full.contains(std::numeric_limits<unsigned>::max()));
    expect_error<std::out_of_range>([&] { full.set(cpu_mask::limit); });
}

void property_partition() {
    std::mt19937 random(0x8e12u);
    for (unsigned trial = 0; trial < 250; ++trial) {
        std::vector<core> cores;
        std::vector<unsigned> e_ids;
        const auto count = 2 + random() % 120;
        for (unsigned id = 0; id < count; ++id) {
            const bool is_e = id == 1 || (id > 1 && (random() & 1));
            if (is_e) e_ids.push_back(id);
            cores.push_back({{id + 2048, id}, is_e ? 100u : 900u});
        }
        std::shuffle(cores.begin(), cores.end(), random);
        const topology t(std::move(cores));
        const auto requested = random() % (count + 5);
        const auto p = t.plan(requested);
        CHECK(p.reserved_cores == std::min<std::size_t>(requested, e_ids.size()));
        CHECK((p.workers & p.reserved).empty());
        CHECK(p.reserved.count() + p.workers.count() == 2 * count);
        CHECK(!p.workers.empty());
        cpu_mask expected;
        for (std::size_t n = 0; n < requested && !e_ids.empty(); ++n) {
            expected.set(e_ids.back());
            expected.set(e_ids.back() + 2048);
            e_ids.pop_back();
        }
        CHECK(p.reserved == expected);
        for (unsigned id = 0; id < count; ++id) {
            CHECK(p.workers.contains(id) == !expected.contains(id));
            CHECK(p.workers.contains(id + 2048) == p.workers.contains(id));
        }
    }
}

unsigned first_cpu(const cpu_mask& mask) {
    for (unsigned cpu = 0; cpu < cpu_mask::limit; ++cpu) {
        if (mask.contains(cpu)) return cpu;
    }
    throw std::runtime_error("empty OS affinity");
}

void live_detection() {
    const auto t = detect_topology();
    CHECK(t.available() == current_affinity());
    CHECK(!t.plan(4).workers.empty());
    const cpu_mask single{first_cpu(t.available())};
    {
        affinity_guard guard(single);
        CHECK(guard.active() && !guard.error());
        CHECK(current_affinity() == single);
        CHECK(detect_topology().available() == single);
    }
    CHECK(current_affinity() == t.available());
}

void injected_guard() {
    // Exercise an injected hybrid layout with real, potentially sparse IDs.
    const auto original = current_affinity();
    const auto first = first_cpu(original);
    std::vector<core> entries;
    for (unsigned cpu = 0; cpu < cpu_mask::limit; ++cpu) {
        if (original.contains(cpu)) entries.push_back({{cpu}, cpu == first ? 1u : 0u});
    }
    const topology t(std::move(entries));
    const auto plan = t.plan(1);
    CHECK(plan.reserved_cores == (original.count() > 1 ? 1u : 0u));
    {
        affinity_guard outer(plan.workers);
        CHECK(outer.active());
        CHECK(current_affinity() == plan.workers);
        CHECK((current_affinity() & plan.reserved).empty());
        {
            affinity_guard inner(cpu_mask{first});
            CHECK(inner.active());
            CHECK(current_affinity() == cpu_mask{first});
        }
        CHECK(current_affinity() == plan.workers);
    }
    CHECK(current_affinity() == original);
}

void nested_restore() {
    const auto original = current_affinity();
    const cpu_mask single{first_cpu(original)};
    {
        affinity_guard outer(single);
        CHECK(outer.active());
        CHECK(current_affinity() == single);
        affinity_guard inner(original);
        CHECK(inner.active() && current_affinity() == single);
        CHECK(!inner.restore() && !inner.active());
        CHECK(!inner.restore());
        CHECK(current_affinity() == single);
        CHECK(!outer.restore() && !outer.active());
        CHECK(current_affinity() == original);
    }
    struct unwind {};
    try {
        affinity_guard scoped(single);
        CHECK(scoped.active());
        throw unwind{};
    } catch (const unwind&) {}
    CHECK(current_affinity() == original);
}

void empty_intersection() {
    const auto original = current_affinity();
    affinity_guard empty(cpu_mask{});
    CHECK(!empty.active() && empty.error() == std::errc::invalid_argument);
    CHECK(empty.restore() == std::errc::invalid_argument);
    CHECK(current_affinity() == original);
    const auto id = first_cpu(original);
    affinity_guard pinned(cpu_mask{id});
    CHECK(pinned.active());
    affinity_guard disjoint(cpu_mask{id ^ 1u});
    CHECK(!disjoint.active() && disjoint.error() == std::errc::invalid_argument);
    CHECK(current_affinity() == cpu_mask{id});
}

void thread_isolation() {
    const auto parent = current_affinity();
    const cpu_mask single{first_cpu(parent)};
    std::latch ready(1), release(1);
    std::exception_ptr failure;
    std::jthread child([&] {
        bool signalled = false;
        try {
            const auto original = current_affinity();
            {
                affinity_guard guard(single);
                ready.count_down();
                signalled = true;
                release.wait();
                CHECK(guard.active() && current_affinity() == single);
            }
            CHECK(current_affinity() == original);
        } catch (...) {
            failure = std::current_exception();
            if (!signalled) ready.count_down();
        }
    });
    ready.wait();
    cpu_mask during;
    try {
        during = current_affinity();
    } catch (...) {
        release.count_down();
        throw;
    }
    release.count_down();
    child.join();
    if (failure) std::rethrow_exception(failure);
    CHECK(during == parent && current_affinity() == parent);
}

void workload_parity() {
    const auto kernels = load::supported_kernels();
    CHECK(!kernels.empty() && kernels.front().dot == load::scalar);
    std::mt19937 random(1234);
    load::bytes x{};
    load::weights w{};
    for (unsigned trial = 0; trial < 128; ++trial) {
        std::int64_t expected = 0;
        for (std::size_t i = 0; i < load::length; ++i) {
            x[i] = trial < 2 ? 255 : static_cast<std::uint8_t>(random());
            w[i] = trial == 0 ? -128 : trial == 1 ? 127 :
                std::bit_cast<std::int8_t>(static_cast<std::uint8_t>(random()));
            expected += x[i] * w[i];
        }
        for (auto kernel : kernels) CHECK(kernel.dot(x, w) == expected);
    }
    for (auto kernel : kernels) std::cout << kernel.name << " verified\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string_view name = argv[1];
    try {
#define RUN(test) if (name == #test) { test(); return 0; }
        RUN(hybrid_8p12e)
        RUN(sparse_smt)
        RUN(reserve_bounds)
        RUN(uniform_capacity)
        RUN(incomplete_capacity)
        RUN(multiple_tiers)
        RUN(invalid_topology)
        RUN(mask_limits)
        RUN(property_partition)
        RUN(live_detection)
        RUN(injected_guard)
        RUN(nested_restore)
        RUN(empty_intersection)
        RUN(thread_isolation)
        RUN(workload_parity)
#if defined(__linux__)
        RUN(sysfs_groups)
        RUN(sysfs_invalid)
        RUN(sysfs_partial)
#endif
#undef RUN
        std::cerr << "Unknown test " << name << '\n';
        return 2;
    } catch (const std::exception& e) {
        std::cerr << name << " failed: " << e.what() << '\n';
        return 1;
    }
}
