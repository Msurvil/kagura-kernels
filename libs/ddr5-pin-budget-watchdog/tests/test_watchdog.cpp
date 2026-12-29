#include <ddr5/pin_budget.hpp>
#include "meminfo.hpp"

#include <array>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <latch>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>

namespace {

using namespace ddr5;
using namespace std::chrono_literals;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #expr); \
    std::abort(); \
} } while (false)

constexpr Bytes max_bytes = std::numeric_limits<Bytes>::max();
constexpr Limits unrestricted{1.0, 0, 0, 0ms};

void check_empty(const Watchdog& w) {
    const auto s = w.stats();
    CHECK(s.pinned_bytes == 0 && s.pageable_bytes == 0);
    CHECK(s.pinned_leases == 0 && s.pageable_leases == 0);
}

void ratio_boundary() {
    MockProbe probe({1001, 1001});
    Watchdog w(probe, {0.25, 0, 0, 0ms});
    CHECK(w.stats().pin_limit_bytes == 250);
    CHECK(w.check(250).tier == Tier::pinned);
    CHECK(w.check(251).reason == Reason::pin_limit);
    CHECK(!w.stats().under_pressure);
    check_empty(w);

    auto large = w.acquire(251);
    CHECK(large && large.decision().tier == Tier::pageable);
    CHECK(large.decision().reason == Reason::pin_limit);
    auto exact = w.acquire(250);
    CHECK(exact.decision().tier == Tier::pinned);
    CHECK(w.stats().under_pressure);
    auto extra = w.acquire(1);
    CHECK(extra.decision().tier == Tier::pageable);
    CHECK(w.stats().pageable_bytes == 252 && w.stats().pageable_leases == 2);
    CHECK(w.stats().pinned_bytes == 250 && w.stats().pinned_leases == 1);
    exact.reset();
    CHECK(w.check(250).tier == Tier::pinned);

    Watchdog disabled(probe, {0, 0, 0, 0ms});
    CHECK(disabled.check(1).reason == Reason::pin_limit);
    CHECK(disabled.check(1).tier == Tier::pageable);
}

void free_floor() {
    MockProbe probe({4 * gib, gib + 123});
    Watchdog w(probe, {1, 1, 0, 0ms});
    CHECK(w.check(124).reason == Reason::free_floor);
    auto pin = w.acquire(100);
    CHECK(pin.decision().tier == Tier::pinned);
    CHECK(w.refresh());
    CHECK(w.check(24).tier == Tier::pageable);
    auto last = w.acquire(23);
    CHECK(last.decision().tier == Tier::pinned);
    CHECK(w.stats().under_pressure);
    auto over = w.acquire(1);
    CHECK(over.decision().tier == Tier::pageable);
    CHECK(over.decision().reason == Reason::free_floor);
    last.reset();
    CHECK(w.check(23).tier == Tier::pageable); // Still charged for "over".
    CHECK(w.check(22).tier == Tier::pinned);
    probe.set({4 * gib, 0});
    CHECK(w.refresh());
    CHECK(w.stats().sample_valid && w.stats().under_pressure);
    CHECK(w.check(1).reason == Reason::free_floor);

    probe.set({10, 10});
    Watchdog fractional(probe, {1, 0x1.01p-30, 0, 0ms});
    CHECK(fractional.stats().min_free_bytes == 2);
    CHECK(fractional.check(8).tier == Tier::pinned);
    CHECK(fractional.check(9).tier == Tier::pageable);
}

void hysteresis() {
    MockProbe probe({1000, 1000});
    Watchdog w(probe, {0.5, 100.0 / gib, 100.0 / gib, 0ms});
    auto base = w.acquire(400);
    auto one = w.acquire(1);
    auto rest = w.acquire(99);
    CHECK(w.stats().under_pressure);
    rest.reset();
    CHECK(w.check(1).reason == Reason::hysteresis);
    CHECK(w.refresh() && w.stats().under_pressure);
    one.reset();
    CHECK(!w.stats().under_pressure);
    CHECK(w.check(100).tier == Tier::pinned);

    probe.set({1000, 500});
    CHECK(w.refresh() && w.stats().under_pressure);
    probe.set({1000, 599});
    CHECK(w.refresh() && w.check(1).reason == Reason::hysteresis);
    base.downgrade(); // Changing tiers must never temporarily credit RAM.
    CHECK(w.stats().under_pressure);
    probe.set({1000, 600});
    CHECK(w.refresh() && !w.stats().under_pressure);
    CHECK(w.check(1).tier == Tier::pinned);
    probe.set({1000, 599});
    CHECK(w.refresh() && !w.stats().under_pressure);
    CHECK(w.check(100).reason == Reason::free_floor);
    CHECK(w.check(99).tier == Tier::pinned); // A forecast cannot set the latch.

    probe.set({1000, 1000});
    Watchdog wide_band(probe, {0.5, 0, 1, 0ms});
    auto full = wide_band.acquire(500);
    CHECK(wide_band.stats().under_pressure);
    full.reset();
    CHECK(!wide_band.stats().under_pressure);
}

void sample_changes() {
    MockProbe probe;
    Watchdog w(probe, {0.5, 0, 0, 0ms});
    CHECK(!w.stats().sample_valid);
    CHECK(w.check(1).reason == Reason::probe_failed);
    CHECK(w.check(1).tier == Tier::pageable);
    probe.set({100, 101});
    CHECK(!w.refresh());
    probe.set({1000, 990});
    CHECK(w.check(1).reason == Reason::probe_failed);
    CHECK(w.refresh());
    auto pin = w.acquire(300);
    probe.set({400, 400});
    CHECK(w.refresh());
    CHECK(w.stats().under_pressure && w.stats().pin_limit_bytes == 200);
    CHECK(w.check(1).tier == Tier::pageable);
    CHECK(pin.decision().tier == Tier::pinned && pin.bytes() == 300);
    probe.set({});
    CHECK(!w.refresh());
    CHECK(w.stats().pinned_bytes == 300);
    CHECK(w.check(1).reason == Reason::probe_failed);
    probe.set({600, 600});
    CHECK(w.refresh() && w.stats().under_pressure);
    pin.reset();
    CHECK(!w.stats().under_pressure);
    check_empty(w);
}

void invalid_limits() {
    MockProbe probe({100, 100});
    const auto rejects = [&](Limits limits) {
        try {
            Watchdog w(probe, limits);
            return false;
        } catch (const std::invalid_argument&) {
            return true;
        }
    };
    for (double value : {-1.0, std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()}) {
        CHECK(rejects({value, 0, 0}));
        CHECK(rejects({1, value, 0}));
        CHECK(rejects({1, 0, value}));
    }
    CHECK(rejects({std::nextafter(1.0, 2.0), 0, 0}));
    CHECK(rejects({1, 0x1p34, 0}));
    CHECK(rejects({1, 0, 0x1p34}));
    CHECK(rejects({1, 0, 0, -1ms}));
    Watchdog w(probe, unrestricted);
    auto zero = w.acquire(0);
    CHECK(!zero && zero.decision().reason == Reason::invalid_size);
    CHECK(w.check(0).tier == Tier::denied);
    check_empty(w);
}

void large_counters() {
    MockProbe probe;
    // Reference values use the exact integer fractions of the input doubles.
    struct Example { Bytes total; double ratio; Bytes expected; };
    constexpr Example examples[]{
        {max_bytes, 1, max_bytes},
        {max_bytes, 0.1, 1844674407370955263ULL},
        {max_bytes, 0x1.fffffffffffffp-1, 18446744073709549567ULL},
        {max_bytes, 0x1p-12, max_bytes >> 12},
        {max_bytes, 0x1p-63, 1},
        {max_bytes, 0x1p-64, 0},
        {max_bytes, std::numeric_limits<double>::denorm_min(), 0},
        {1894320002354111243ULL, 0.8728212, 1653402657638718131ULL},
        {14839118062457649852ULL, 0.00017294, 2566277077721426ULL},
        {100, 0.3, 29},
    };
    for (const auto& e : examples) {
        probe.set({e.total, e.total});
        Watchdog w(probe, {e.ratio, 0, 0, 0ms});
        CHECK(w.stats().pin_limit_bytes == e.expected);
        if (e.expected) {
            CHECK(w.check(e.expected).tier == Tier::pinned);
        }
        if (e.expected < e.total) {
            CHECK(w.check(e.expected + 1).tier == Tier::pageable);
        }
    }
    probe.set({max_bytes, max_bytes});
    Watchdog w(probe, unrestricted);
    auto full = w.acquire(max_bytes);
    CHECK(full.bytes() == max_bytes && w.stats().pinned_bytes == max_bytes);
    CHECK(w.check(1).reason == Reason::accounting_overflow);
    full.downgrade();
    CHECK(w.stats().pageable_bytes == max_bytes);
    CHECK(!w.acquire(1));
    full.reset();
    check_empty(w);
    Watchdog huge_floor(probe, {1, std::nextafter(0x1p34, 0.0), 0, 0ms});
    CHECK(huge_floor.stats().min_free_bytes == max_bytes - 2047);
    CHECK(huge_floor.check(2048).reason == Reason::free_floor);
}

void ratio_parity() {
    // Independent bit-by-bit division. Appending a bit to "total" doubles
    // the quotient and adds at most two more units from the remainder.
    std::mt19937_64 random(99);
    for (int i = 0; i < 10000; ++i) {
        const auto total = random() | Bytes{1};
        const auto numerator = random() % (Bytes{1} << 53);
        const auto bits = 53 + static_cast<int>(random() % 10);
        const auto denominator = Bytes{1} << bits;
        Bytes expected = 0, remainder = 0;
        for (int j = 63; j >= 0; --j) {
            remainder = remainder * 2 + ((total >> j) & 1) * numerator;
            expected = expected * 2 + remainder / denominator;
            remainder %= denominator;
        }
        const auto ratio = std::ldexp(static_cast<double>(numerator), -bits);
        MockProbe probe({total, total});
        Watchdog w(probe, {ratio, 0, 0, 0ms});
        CHECK(w.stats().pin_limit_bytes == expected);
    }
}

void lease_lifetime() {
    static_assert(!std::is_copy_constructible_v<Lease>);
    static_assert(std::is_nothrow_move_constructible_v<Lease>);
    static_assert(std::is_nothrow_move_assignable_v<Lease>);
    Lease survivor;
    {
        MockProbe probe({100, 100});
        Watchdog w(probe, unrestricted);
        auto a = w.acquire(11);
        auto b = w.acquire(13);
        survivor = std::move(a);
        CHECK(!a && a.bytes() == 0 && a.decision().tier == Tier::denied);
        a.reset();
        survivor = std::move(b);
        CHECK(!b && w.stats().pinned_bytes == 13);
        survivor.downgrade();
        survivor.downgrade();
        CHECK(w.stats().pinned_leases == 0 && w.stats().pageable_leases == 1);
        CHECK(w.stats().pageable_bytes == 13);
        CHECK(survivor.decision().reason == Reason::lock_failed);
        Lease moved(std::move(survivor));
        CHECK(!survivor && moved.bytes() == 13);
        moved.reset();
        moved.reset();
        check_empty(w);
        survivor = w.acquire(31);
    }
    CHECK(survivor && survivor.bytes() == 31);
    survivor.downgrade();
    survivor.reset();
    CHECK(!survivor);
}

void mixed_workload() {
    constexpr Bytes total = 16384, cap = total / 4, floor = 1024, margin = 512;
    MockProbe probe({total, total});
    Watchdog w(probe, {0.25, double(floor) / gib, double(margin) / gib, 0ms});
    std::mt19937 random(42);
    std::array<Lease, 24> leases;
    Bytes available = total;
    bool pressure = false;

    // Recompute counters from the owners, independently of the delta accounting.
    const auto verify = [&] {
        Bytes pinned{}, pageable{}, pins{}, pages{};
        for (const auto& lease : leases) {
            if (lease.decision().tier == Tier::pinned) {
                pinned += lease.bytes();
                ++pins;
            } else if (lease.decision().tier == Tier::pageable) {
                pageable += lease.bytes();
                ++pages;
            } else {
                CHECK(!lease);
            }
        }
        const auto stats = w.stats();
        CHECK(stats.pinned_bytes == pinned && stats.pageable_bytes == pageable);
        CHECK(stats.pinned_leases == pins && stats.pageable_leases == pages);
        CHECK(pinned <= cap);
        const auto needed = pinned + pageable + floor;
        if (pinned == cap || needed >= available) {
            pressure = true;
        } else if (pinned + margin <= cap && needed + margin <= available) {
            pressure = false;
        }
        CHECK(pressure == stats.under_pressure);
    };
    for (int i = 0; i < 30000; ++i) {
        auto& slot = leases[random() % leases.size()];
        if (i % 13 == 0) {
            available = random() % (total + 1);
            probe.set({total, available});
            CHECK(w.refresh());
        } else if (slot) {
            if (random() % 4 == 0) {
                slot.downgrade();
            } else {
                slot.reset();
            }
        } else {
            const auto bytes = 1 + random() % 1024;
            const auto s = w.stats();
            const bool safe = !pressure && s.pinned_bytes + bytes <= cap &&
                s.pinned_bytes + s.pageable_bytes + floor + bytes <= available;
            const auto forecast = w.check(bytes);
            slot = w.acquire(bytes);
            CHECK(slot && slot.bytes() == bytes);
            CHECK(slot.decision().tier == (safe ? Tier::pinned : Tier::pageable));
            CHECK(slot.decision().tier == forecast.tier);
            CHECK(slot.decision().reason == forecast.reason);
        }
        verify();
    }
    for (auto& lease : leases) {
        lease.reset();
    }
    check_empty(w);
}

void concurrent_admission() {
    MockProbe probe({1000, 1000});
    Watchdog w(probe, {0.25, 0, 0, 0ms});
    constexpr int workers = 8, rounds = 100;
    std::barrier gate(workers + 1);
    std::array<std::thread, workers> threads;
    for (auto& thread : threads) {
        thread = std::thread([&] {
            for (int i = 0; i < rounds; ++i) {
                gate.arrive_and_wait();
                auto lease = w.acquire(100);
                CHECK(lease);
                gate.arrive_and_wait();
                gate.arrive_and_wait();
                lease.reset();
                gate.arrive_and_wait();
            }
        });
    }
    for (int i = 0; i < rounds; ++i) {
        gate.arrive_and_wait();
        CHECK(w.refresh());
        gate.arrive_and_wait();
        const auto s = w.stats();
        CHECK(s.pinned_leases == 2 && s.pinned_bytes == 200);
        CHECK(s.pageable_leases == 6 && s.pageable_bytes == 600);
        gate.arrive_and_wait();
        gate.arrive_and_wait();
        check_empty(w);
    }
    for (auto& thread : threads) {
        thread.join();
    }
}

void concurrent_refresh() {
    class PausedProbe final : public MemoryProbe {
    public:
        std::latch entered{1}, resume{1};
        int calls{};
        MemorySample sample() noexcept override {
            if (++calls == 1) {
                return {100, 100};
            }
            entered.count_down();
            resume.wait();
            return {100, 0};
        }
    } probe;
    Watchdog w(probe, unrestricted);
    std::thread polling([&] { CHECK(w.refresh()); });
    probe.entered.wait();
    CHECK(w.check(5).tier == Tier::pinned);
    auto live = w.acquire(5);
    CHECK(live.decision().tier == Tier::pinned);
    probe.resume.count_down();
    polling.join();
    CHECK(probe.calls == 2);
    CHECK(w.check(1).reason == Reason::free_floor);
    CHECK(w.stats().pinned_bytes == 5);
}

void probe_expiry() {
    MockProbe probe({1000, 1000});
    Watchdog w(probe, {1, 0, 0, 2ms});
    std::this_thread::sleep_for(10ms);
    CHECK(w.stats().under_pressure && !w.stats().sample_valid);
    CHECK(w.check(1).reason == Reason::sample_expired);
    CHECK(w.acquire(1).decision().tier == Tier::pageable);
    check_empty(w);
    Watchdog timeless(probe, unrestricted);
    CHECK(timeless.stats().sample_valid);
    CHECK(timeless.check(1).tier == Tier::pinned);
}

void meminfo() {
    using detail::parse_meminfo;
    auto sample = parse_meminfo("MemFree: 3 kB\nMemAvailable:\t9 kB\r\nFoo: 80\nMemTotal: 10 kB");
    CHECK(sample.total_bytes == 10240 && sample.available_bytes == 9216);
    sample = parse_meminfo("MemTotal: 10 kB\nMemFree: 2 kB\n");
    CHECK(sample.available_bytes == 2048);
    sample = parse_meminfo("MemTotal: 10 kB\nMemAvailable: 0 kB\nMemFree: 2 kB\n");
    CHECK(sample.valid() && sample.available_bytes == 0);
    for (const auto* text : {
            "", "MemTotal: 1 kB\n", "MemAvailable: 1 kB\n",
            "MemTotal: 0 kB\nMemFree: 0 kB\n",
            "MemTotal: 2 kB\nMemAvailable: 3 kB\n",
            "MemTotal: 2 kB\nMemAvailable: -1 kB\nMemFree: 1 kB",
            "MemTotal: 2 kB\nMemAvailable: 1 MB\n",
            "MemTotal: 2 kB\nMemAvailable: 1 kBjunk\n",
            "MemTotal: 2 kB\nMemAvailable: 1 kB\nMemAvailable: 0 kB\n",
            "MemTotal: 18446744073709551616 kB\nMemFree: 1 kB\n",
            "MemTotal: 18014398509481984 kB\nMemFree: 1 kB\n"}) {
        CHECK(!parse_meminfo(text).valid());
    }
}

void system_probe() {
    SystemProbe probe;
    const auto sample = probe.sample();
    CHECK(sample.valid());
    Watchdog w;
    CHECK(w.refresh());
    const auto s = w.stats();
    CHECK(s.sample_valid && s.memory.valid());
    CHECK(s.min_free_bytes == gib);
    CHECK(s.pin_limit_bytes == s.memory.total_bytes / 4);
    check_empty(w);
}

void host_buffers() {
    static_assert(!std::is_copy_constructible_v<Buffer>);
    static_assert(std::is_nothrow_move_constructible_v<Buffer>);
    static_assert(std::is_nothrow_move_assignable_v<Buffer>);
    MockProbe probe({gib, gib});
    Watchdog w(probe, unrestricted);
    CHECK(w.allocate(0).decision().reason == Reason::invalid_size);
    CHECK(w.allocate(std::numeric_limits<std::size_t>::max()).decision().reason ==
          Reason::invalid_size);
    auto a = w.allocate(1);
    CHECK(a && a.size() == 1);
    const auto page = static_cast<std::size_t>(a.charged_bytes());
    CHECK(page > 1);
    CHECK(a.decision().tier == Tier::pinned || a.decision().reason == Reason::lock_failed);
    a.data()[0] = std::byte{42};
    auto b = w.allocate(page + 1);
    CHECK(b && b.charged_bytes() == 2 * page);
    b.data()[page] = std::byte{19};
    CHECK(w.stats().pinned_bytes + w.stats().pageable_bytes == 3 * page);
    b = std::move(a);
    CHECK(!a && b && b.data()[0] == std::byte{42});
    CHECK(w.stats().pinned_bytes + w.stats().pageable_bytes == page);
    Buffer c(std::move(b));
    CHECK(!b && c.charged_bytes() == page);
    c.reset();
    c.reset();
    check_empty(w);

    Watchdog no_pins(probe, {0, 0, 0, 0ms});
    auto pageable = no_pins.allocate(page);
    CHECK(pageable && pageable.decision().tier == Tier::pageable);
    CHECK(pageable.decision().reason == Reason::pin_limit);
    CHECK(no_pins.stats().pageable_bytes == page);
    pageable.reset();
    check_empty(no_pins);

    probe.set({gib, page - 1});
    auto unsafe = w.allocate(1);
    CHECK(!unsafe && unsafe.decision().reason == Reason::free_floor);
    probe.set({});
    auto failed = w.allocate(1);
    CHECK(!failed && failed.decision().reason == Reason::probe_failed);
    check_empty(w);

    Buffer survivor;
    {
        Watchdog temporary(probe, unrestricted);
        probe.set({gib, gib});
        survivor = temporary.allocate(10);
    }
    CHECK(survivor && survivor.size() == 10);
    survivor.reset();
}

} // namespace

int main(int argc, char** argv) {
    struct Test { std::string_view name; void (*run)(); };
#define TEST(fn) Test{#fn, fn}
    const Test tests[]{
        TEST(ratio_boundary), TEST(free_floor), TEST(hysteresis), TEST(sample_changes),
        TEST(invalid_limits), TEST(large_counters), TEST(ratio_parity),
        TEST(lease_lifetime), TEST(mixed_workload), TEST(concurrent_admission),
        TEST(concurrent_refresh), TEST(probe_expiry), TEST(meminfo), TEST(system_probe), TEST(host_buffers)
    };
#undef TEST
    for (const auto& test : tests) {
        if (argc == 2 && test.name == argv[1]) {
            test.run();
            return 0;
        }
    }
    std::fprintf(stderr, "Expected the name of one watchdog test\n");
    return 1;
}
