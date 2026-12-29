// SPDX-License-Identifier: MIT
#include <numa/slab_pool.hpp>

#include <algorithm>
#include <array>
#include <barrier>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>

#ifdef __linux__
#include <sys/mman.h>
#include <sys/resource.h>
#endif

namespace {

using numa::AlignedSlab;
using numa::PinnedSlabPool;
constexpr std::size_t unit = 64 * 1024;
constexpr std::size_t huge = 2 * 1024 * 1024;

static_assert(!std::is_copy_constructible_v<AlignedSlab>);
static_assert(std::is_nothrow_move_constructible_v<AlignedSlab>);
static_assert(std::is_nothrow_move_assignable_v<AlignedSlab>);
static_assert(!std::is_default_constructible_v<PinnedSlabPool>);
static_assert(!std::is_constructible_v<PinnedSlabPool, std::size_t>);

// Keep checks active in optimized builds and fail immediately on worker errors.
[[noreturn]] void fail(const char* expression, int line) {
    std::fprintf(stderr, "test_slab_pool.cpp:%d: check failed: %s\n", line, expression);
    std::abort();
}
#define CHECK(expression) do { if (!(expression)) fail(#expression, __LINE__); } while (false)

void check_payload(AlignedSlab& slab) {
    CHECK(slab && slab.size() >= unit);
    std::fill_n(slab.data(), slab.size(), std::byte{0xa5});
    CHECK(std::all_of(slab.data(), slab.data() + slab.size(),
                      [](std::byte value) { return value == std::byte{0xa5}; }));
}

void alignment() {
    for (const std::size_t boundary : {std::size_t{4096}, unit, huge}) {
        PinnedSlabPool pool(PinnedSlabPool::max_slab_bytes, 0, boundary);
        for (std::size_t bytes = unit; bytes <= PinnedSlabPool::max_slab_bytes; bytes *= 2) {
            for (const auto request : {bytes == unit ? 1 : bytes / 2 + 1, bytes}) {
                auto slab = pool.acquire_slab(request);
                CHECK(slab && !slab.is_pinned() && slab.size() == bytes);
                CHECK(reinterpret_cast<std::uintptr_t>(slab.data()) % boundary == 0);
                slab.data()[0] = std::byte{1};
                slab.data()[bytes - 1] = std::byte{2};
            }
        }
        CHECK(pool.stats().peak_bytes <= PinnedSlabPool::max_slab_bytes);
    }
    bool rejected = false;
    try {
        PinnedSlabPool invalid(unit, 0, 12345);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    CHECK(rejected);
}

void budget() {
    PinnedSlabPool empty(0, 0);
    CHECK(!empty.acquire_slab(1, true));
    CHECK(empty.stats().pin_fallbacks == 0);
    PinnedSlabPool pool(3 * unit - 1, unit);
    CHECK(!pool.acquire_slab(0));
    CHECK(!pool.acquire_slab(PinnedSlabPool::max_slab_bytes + 1));
    CHECK(!pool.acquire_slab(std::numeric_limits<std::size_t>::max()));
    CHECK(pool.stats().allocated_bytes == 0);

    auto first = pool.acquire_slab(1);
    CHECK(first && !pool.acquire_slab(unit + 1));
    auto second = pool.acquire_slab(unit);
    CHECK(second && !pool.acquire_slab(1, true));
    CHECK(pool.stats().active_slabs == 2);
    CHECK(pool.stats().allocated_bytes == 2 * unit);
    CHECK(pool.stats().pin_fallbacks == 0);

    first.reset();
    CHECK(!pool.acquire_slab(2 * unit));
    CHECK(pool.stats().cached_bytes == unit);
    second.reset();
    // An idle smaller class may be evicted to fit a larger request.
    auto larger = pool.acquire_slab(unit + 1);
    CHECK(larger && larger.size() == 2 * unit);
    CHECK(pool.stats().cached_bytes == 0);
    CHECK(pool.stats().allocated_bytes == 2 * unit);
    CHECK(pool.stats().peak_bytes == 2 * unit);
    CHECK(pool.trim_unused() == 0);
    CHECK(!pool.acquire_slab(1));
    check_payload(larger);
}

void pinning() {
    for (auto limit : {std::size_t{0}, unit - 1}) {
        PinnedSlabPool pool(2 * unit, limit);
        auto fallback = pool.acquire_slab(1, true);
        CHECK(fallback && !fallback.is_pinned());
        check_payload(fallback);
        CHECK(pool.stats().pinned_bytes == 0 && pool.stats().pin_fallbacks == 1);
        fallback.reset();
        fallback = pool.acquire_slab(unit, true);
        CHECK(fallback && !fallback.is_pinned());
        CHECK(pool.stats().pin_fallbacks == 2 && pool.stats().recycle_hits == 1);
    }

    PinnedSlabPool pool(3 * unit, unit);
    auto first = pool.acquire_slab(unit, true);
    CHECK(first);
    const bool locked = first.is_pinned();
    const std::size_t pinned = locked ? unit : 0;
    CHECK(pool.stats().pinned_bytes == pinned);
    CHECK(pool.stats().pin_fallbacks == (locked ? 0u : 1u));
    auto second = pool.acquire_slab(unit, true);
    CHECK(second && !(locked && second.is_pinned()));
    const auto locked_bytes = pinned + (second.is_pinned() ? unit : 0);
    CHECK(pool.stats().pinned_bytes == locked_bytes);
    CHECK(pool.stats().pin_fallbacks == 2 - locked_bytes / unit);
    check_payload(second);
    second.reset();
    first.reset();

    const auto before = pool.stats();
    CHECK(before.cached_bytes == 2 * unit && before.pinned_bytes == locked_bytes);
    auto again = pool.acquire_slab(unit, true);
    CHECK(again);
    if (before.pinned_bytes != 0) {
        CHECK(again.is_pinned() && pool.stats().pin_fallbacks == before.pin_fallbacks);
    }
    CHECK(pool.stats().recycle_hits == 1);
    auto plain = pool.acquire_slab(unit, false);
    CHECK(plain && !plain.is_pinned());
    CHECK(pool.stats().pinned_bytes == (again.is_pinned() ? unit : 0));
    again.reset();
    auto converted = pool.acquire_slab(unit, false);
    CHECK(converted && !converted.is_pinned());
    CHECK(pool.stats().pinned_bytes == 0);
    converted.reset();
    auto retried = pool.acquire_slab(unit, true);
    CHECK(retried && pool.stats().pinned_bytes == (retried.is_pinned() ? unit : 0));
    retried.reset();
    CHECK(pool.trim_unused() == unit && pool.stats().pinned_bytes == 0);
    CHECK(pool.stats().allocated_bytes == unit && pool.stats().active_slabs == 1);

    // An idle lock in another class still counts against the pin budget.
    PinnedSlabPool mixed(3 * unit, 2 * unit);
    auto large = mixed.acquire_slab(2 * unit, true);
    CHECK(large);
    const bool retained = large.is_pinned();
    large.reset();
    auto small = mixed.acquire_slab(1, true);
    CHECK(small);
    if (retained) {
        CHECK(!small.is_pinned() && mixed.stats().pin_fallbacks == 1);
        CHECK(mixed.stats().pinned_bytes == 2 * unit);
    }
    CHECK(mixed.trim_unused() == 2 * unit);
    CHECK(mixed.stats().pinned_bytes == (small.is_pinned() ? unit : 0));
}

#ifdef __linux__
// This case runs in its own process. Probe the real syscall wrapper as privileged
// processes and sanitizer runtimes can succeed even with a zero memlock limit.
void check_os_lock() {
    PinnedSlabPool pool(unit, unit);
    auto probe = pool.acquire_slab(unit);
    CHECK(probe);
    const bool allowed = ::mlock(probe.data(), unit) == 0;
    if (allowed) {
        CHECK(::munlock(probe.data(), unit) == 0);
    }
    probe.reset();
    auto slab = pool.acquire_slab(unit, true);
    CHECK(slab && slab.is_pinned() == allowed);
    CHECK(pool.stats().pin_fallbacks == (allowed ? 0u : 1u));
    CHECK(pool.stats().pinned_bytes == (allowed ? unit : 0));
    check_payload(slab);
    std::printf("mlock %s, pool %s\n", allowed ? "accepted" : "refused",
                slab.is_pinned() ? "pinned" : "fell back");
}

void memlock_limit() {
    check_os_lock();
    rlimit limit{};
    CHECK(::getrlimit(RLIMIT_MEMLOCK, &limit) == 0);
    limit.rlim_cur = 0;
    CHECK(::setrlimit(RLIMIT_MEMLOCK, &limit) == 0);
    check_os_lock();
}
#endif

void recycle() {
    PinnedSlabPool pool(4 * unit, 0);
    auto held = pool.acquire_slab(unit);
    auto original = pool.acquire_slab(unit + 1);
    CHECK(held && original);
    const auto* address = original.data();
    CHECK(pool.release_slab(original));
    CHECK(!original && !pool.release_slab(original));
    for (int i = 0; i < 10000; ++i) {
        auto hit = pool.acquire_slab(2 * unit);
        CHECK(hit && hit.data() == address);
        CHECK(pool.stats().cached_bytes == 0);
    }
    const auto stats = pool.stats();
    CHECK(stats.recycle_hits == 10000);
    CHECK(stats.cached_bytes == 2 * unit && stats.allocated_bytes == 3 * unit);
    CHECK(stats.active_slabs == 1 && stats.peak_bytes == 3 * unit);
    CHECK(pool.trim_unused() == 2 * unit);
    CHECK(pool.stats().allocated_bytes == unit && pool.stats().cached_bytes == 0);
    check_payload(held);
    held.reset();
    CHECK(pool.trim_unused() == unit);
    CHECK(pool.trim_unused() == 0);
    CHECK(pool.stats().allocated_bytes == 0 && pool.stats().active_slabs == 0);
    CHECK(pool.stats().peak_bytes == 3 * unit && pool.stats().recycle_hits == 10000);
}

void lifetime() {
    PinnedSlabPool pool(2 * unit, 0);
    {
        AlignedSlab empty;
        CHECK(!empty && empty.data() == nullptr && empty.size() == 0 && !empty.is_pinned());
        auto source = pool.acquire_slab(1);
        AlignedSlab moved(std::move(source));
        CHECK(!source && moved && pool.stats().active_slabs == 1);
        auto target = pool.acquire_slab(unit);
        CHECK(target && pool.stats().active_slabs == 2);
        target = std::move(moved);
        CHECK(target && !moved && pool.stats().active_slabs == 1);
        PinnedSlabPool other(unit, 0);
        CHECK(!other.release_slab(target) && target);
        CHECK(other.stats().allocated_bytes == 0 && pool.stats().active_slabs == 1);
    }
    CHECK(pool.stats().active_slabs == 0 && pool.stats().cached_bytes == 2 * unit);

    AlignedSlab surviving;
    {
        PinnedSlabPool short_lived(2 * unit, unit);
        surviving = short_lived.acquire_slab(unit, true);
        CHECK(surviving);
        surviving.data()[0] = std::byte{42};
        auto cached = short_lived.acquire_slab(unit);
        CHECK(cached);
    }
    CHECK(surviving.data()[0] == std::byte{42});
    surviving.reset();
    surviving.reset();
    CHECK(!surviving);
}

void ram() {
    const auto available = numa::available_ram_bytes();
    CHECK(available.has_value());
    CHECK(*available > 0);
}

void concurrency() {
    constexpr std::size_t threads = 4;
    constexpr std::size_t iterations = 50000;
    PinnedSlabPool pool(threads * unit, 2 * unit);
    std::barrier start(threads);
    std::array<std::thread, threads> workers;
    std::array<std::uint64_t, threads> fallbacks{};
    for (std::size_t id = 0; id < threads; ++id) {
        workers[id] = std::thread([&, id] {
            const auto marker = static_cast<std::byte>(id + 1);
            for (std::size_t i = 0; i < iterations; ++i) {
                const bool try_lock = i % 509 == 0;
                auto slab = pool.acquire_slab(unit, try_lock);
                CHECK(slab && slab.size() == unit && (try_lock || !slab.is_pinned()));
                fallbacks[id] += try_lock && !slab.is_pinned();
                slab.data()[0] = marker;
                slab.data()[unit - 1] = marker;
                if (i == 0) {
                    // Hold all four slots while each thread tries to exceed the cap.
                    start.arrive_and_wait();
                    CHECK(pool.stats().active_slabs == threads);
                    CHECK(!pool.acquire_slab(1));
                    start.arrive_and_wait();
                }
                if (i % 127 == 0) {
                    const auto stats = pool.stats();
                    CHECK(stats.allocated_bytes == threads * unit);
                    CHECK(stats.active_slabs * unit + stats.cached_bytes == stats.allocated_bytes);
                    CHECK(stats.pinned_bytes <= 2 * unit);
                }
                CHECK(slab.data()[0] == marker && slab.data()[unit - 1] == marker);
                if (i % 2 == 0) {
                    CHECK(pool.release_slab(slab));
                }
            }
        });
    }
    std::uint64_t expected = 0;
    for (std::size_t id = 0; id < threads; ++id) {
        workers[id].join();
        expected += fallbacks[id];
    }
    const auto stats = pool.stats();
    CHECK(stats.active_slabs == 0 && stats.peak_bytes == threads * unit);
    CHECK(stats.pin_fallbacks == expected && expected >= 2);
    CHECK(stats.recycle_hits == threads * (iterations - 1));
    CHECK(pool.trim_unused() == threads * unit);
    CHECK(pool.stats().allocated_bytes == 0 && pool.stats().pinned_bytes == 0);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        return 2;
    }
    const std::string_view name(argv[1]);
    if (name == "alignment") alignment();
    else if (name == "budget") budget();
    else if (name == "pinning") pinning();
    else if (name == "recycle") recycle();
    else if (name == "lifetime") lifetime();
    else if (name == "ram") ram();
    else if (name == "concurrency") concurrency();
#ifdef __linux__
    else if (name == "memlock_limit") memlock_limit();
#endif
    else return 2;
}
