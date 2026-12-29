// SPDX-License-Identifier: MIT
#include "doorbell/doorbell.hpp"

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string_view>
#include <thread>

namespace {
using namespace doorbell;
using namespace std::chrono_literals;
using U64 = std::uint64_t;
constexpr U64 largest = std::numeric_limits<U64>::max();

void check(bool ok, const char* expression, int line) {
    if (!ok) {
        std::cerr << "Check failed at line " << line << " (" << expression << ")\n";
        std::exit(EXIT_FAILURE);
    }
}
#define CHECK(expr) check((expr), #expr, __LINE__)

U64 value_for(U64 n) {
    return (n * 0x9e3779b97f4a7c15ULL) ^ 0x5a5a5a5a5a5a5a5aULL;
}

void immediate() {
    DoorbellSlot slot;
    AdaptiveWaiter waiter(slot);
    for (U64 i = 1; i <= 1000; ++i) {
        slot.publish(i, value_for(i));
        CHECK(waiter.wait_until(i, 0) == WaitStatus::Ready);
        CHECK(slot.payload.load(std::memory_order_relaxed) == value_for(i));
    }
    const auto d = waiter.diagnostics();
    CHECK(d.stage1_hits == 1000 && d.latency.count == 1000);
    CHECK(d.stage2_entries + d.stage3_entries + d.stage4_entries == 0);
    CHECK(d.timeouts + d.errors == 0);
    waiter.reset_diagnostics();
    CHECK(waiter.diagnostics().stage1_hits == 0);
    CHECK(waiter.diagnostics().latency.max_ns == 0);
}

void timeout() {
    DoorbellSlot slot;
    AdaptiveWaiter waiter(slot);
    const auto start = std::chrono::steady_clock::now();
    CHECK(waiter.wait_until(1, 3000) == WaitStatus::Timeout);
    CHECK(std::chrono::steady_clock::now() - start >= 3ms);
    CHECK(waiter.wait_until(1, 0) == WaitStatus::Timeout);
    const auto d = waiter.diagnostics();
    CHECK(d.timeouts == 2 && d.stage4_entries == 2 && d.latency.count == 2);
    CHECK(d.latency.max_ns >= 3'000'000);
    CHECK(d.probes == 0 && d.blocks == 0);
}

void sequence() {
    static_assert(reached(0, largest) && !reached(largest, 0));
    static_assert(!reached(0, U64{1} << 63) && !reached(U64{1} << 63, 0));
    DoorbellSlot slot;
    AdaptiveWaiter waiter(slot);
    slot.publish(largest - 5, 11);
    CHECK(waiter.wait_until(largest, 0) == WaitStatus::Timeout);
    slot.publish(largest - 1, 22);
    CHECK(waiter.wait_until(largest - 3, 0) == WaitStatus::Ready);
    CHECK(waiter.wait_until(0, 0) == WaitStatus::Timeout);
    slot.publish(0, 33);
    CHECK(waiter.wait_until(largest, 0) == WaitStatus::Ready);
    CHECK(waiter.wait_until(0, 0) == WaitStatus::Ready);
    slot.publish(100, 44);
    CHECK(waiter.wait_until(42, largest) == WaitStatus::Ready);
    CHECK(waiter.wait_until(101, 0) == WaitStatus::Timeout);
    CHECK(slot.payload.load(std::memory_order_relaxed) == 44);
}

void histogram() {
    LatencyHistogram h;
    CHECK(h.summary().count == 0 && h.summary().p99_ns == 0);
    for (U64 ns = 1; ns <= 100; ++ns) h.record(ns);
    const auto s = h.summary();
    CHECK(s.count == 100 && s.max_ns == 100);
    CHECK(s.p50_ns == 50 && s.p95_ns == 95 && s.p99_ns == 99);
    h.reset();
    h.record(0);
    h.record(64);
    h.record(128);
    h.record(largest);
    const auto edges = h.summary();
    CHECK(edges.p50_ns == 65 && edges.p95_ns == largest);
    CHECK(edges.p99_ns == largest && edges.max_ns == largest);
    for (unsigned bit = 0; bit < 64; ++bit) {
        h.reset();
        const U64 ns = U64{1} << bit;
        h.record(ns);
        h.record(largest);
        CHECK(h.summary().p50_ns == ns + (bit < 6 ? 0 : ns / 32 - 1));
    }
}

void backoff() {
    for (const bool enable : {false, true}) {
        DoorbellSlot slot;
        WaitConfig config;
        config.enable_waitpkg = enable;
        config.hot_spin_us = 0;
        config.tpause_us = largest;
        AdaptiveWaiter waiter(slot, config);
        CHECK(waiter.uses_waitpkg() == (enable && waitpkg_supported()));
        CHECK(waiter.wait_until(1, 20'000) == WaitStatus::Timeout);
        const auto d = waiter.diagnostics();
        CHECK(d.stage2_entries == 1 && d.stage3_entries == 0);
        CHECK(d.stage4_entries == 1 && d.timeouts == 1);
    }
}

struct Script {
    DoorbellSlot slot;
    unsigned queries = 0;
    unsigned publish_on_query = 0;
    ProbeResult query_result = ProbeResult::Pending;
    ProbeResult block_result = ProbeResult::Pending;
    bool publish_on_block = false;

    static ProbeResult query(void* p) noexcept {
        auto& s = *static_cast<Script*>(p);
        if (++s.queries == s.publish_on_query) s.slot.publish(1, 123);
        return s.query_result;
    }

    static ProbeResult block(void* p) noexcept {
        auto& s = *static_cast<Script*>(p);
        if (s.publish_on_block) s.slot.publish(1, 456);
        return s.block_result;
    }
};

void probes() {
    Script s;
    AdaptiveWaiter waiter(s.slot, {}, {&s, Script::query});
    s.query_result = ProbeResult::Error;
    CHECK(waiter.wait_until(1, 0) == WaitStatus::ProbeError);
    s.query_result = ProbeResult::Complete;
    CHECK(waiter.wait_until(1, 0) == WaitStatus::ProtocolError);
    s.publish_on_query = 3;
    CHECK(waiter.wait_until(1, 0) == WaitStatus::Ready);
    CHECK(s.slot.payload.load(std::memory_order_relaxed) == 123);
    CHECK(waiter.wait_until(1, 0) == WaitStatus::Ready);
    const auto d = waiter.diagnostics();
    CHECK(d.errors == 2 && d.probes == 3 && d.timeouts == 0);
    CHECK(d.stage1_hits == 1 && d.stage4_hits == 1);
}

// Each request acknowledges consumption of the previous payload.
void await_request(std::atomic<U64>& request, U64 target) {
    auto n = request.load(std::memory_order_acquire);
    while (n < target) {
        request.wait(n, std::memory_order_acquire);
        n = request.load(std::memory_order_acquire);
    }
}

struct DeadlineRace {
    DoorbellSlot slot;
    std::atomic<U64> request{0};
    std::atomic<U64> published{0};
    U64 target{};

    static ProbeResult query(void* p) noexcept {
        auto& race = *static_cast<DeadlineRace*>(p);
        race.request.store(race.target, std::memory_order_release);
        race.request.notify_one();
        // Deliberately return a stale event result after publication.
        while (race.published.load(std::memory_order_acquire) < race.target)
            std::this_thread::yield();
        return ProbeResult::Pending;
    }
};

void deadline() {
    constexpr U64 rounds = 2000;
    DeadlineRace race;
    AdaptiveWaiter waiter(race.slot, {}, {&race, DeadlineRace::query});
    std::thread producer([&] {
        for (U64 i = 1; i <= rounds; ++i) {
            await_request(race.request, i);
            race.slot.publish(i, value_for(i));
            race.published.store(i, std::memory_order_release);
        }
    });
    for (U64 i = 1; i <= rounds; ++i) {
        race.target = i;
        CHECK(waiter.wait_until(i, 0) == WaitStatus::Ready);
        CHECK(race.slot.payload.load(std::memory_order_relaxed) == value_for(i));
    }
    producer.join();
    const auto d = waiter.diagnostics();
    CHECK(d.timeouts == 0 && d.stage4_hits == rounds && d.probes == rounds);
    std::cout << "Forced publications during final probe " << d.stage4_hits
              << ", false timeouts " << d.timeouts << '\n';
}

void fallback() {
    Script s;
    AdaptiveWaiter waiter(s.slot, {}, {&s, Script::query, Script::block});
    CHECK(waiter.wait_until(1, 0) == WaitStatus::Timeout);
    CHECK(s.queries == 2);
    s.block_result = ProbeResult::Error;
    CHECK(waiter.wait_until(1, 0) == WaitStatus::ProbeError);
    s.block_result = ProbeResult::Complete;
    CHECK(waiter.wait_until(1, 0) == WaitStatus::ProtocolError);
    s.publish_on_block = true;
    CHECK(waiter.wait_until(1, 0) == WaitStatus::Ready);
    CHECK(s.slot.payload.load(std::memory_order_relaxed) == 456);
    const auto d = waiter.diagnostics();
    CHECK(d.blocks == 4 && d.probes == 5 && d.stage4_hits == 1);
    CHECK(d.errors == 2 && d.timeouts == 1);
    Script late;
    late.publish_on_query = 2;
    AdaptiveWaiter retry(late.slot, {}, {&late, Script::query, Script::block});
    CHECK(retry.wait_until(1, 0) == WaitStatus::Ready);
    CHECK(retry.diagnostics().blocks == 1 && retry.diagnostics().probes == 2);
}

void transitions() {
    Script s;
    s.publish_on_query = 3;
    WaitConfig config;
    config.hot_spin_us = 0;
    config.tpause_us = 0;
    config.probe_interval_us = 50;
    config.sleep_us = 25;
    AdaptiveWaiter waiter(s.slot, config, {&s, Script::query});
    CHECK(waiter.wait_until(1, largest) == WaitStatus::Ready);
    const auto d = waiter.diagnostics();
    CHECK(d.stage3_hits == 1 && d.stage3_entries == 1 && d.probes == 3);
    CHECK(d.stage2_entries == 0 && d.stage4_entries == 0);
    CHECK(d.latency.max_ns >= 100'000);
    // The final probe must run even if the periodic query is not yet due.
    Script t;
    t.publish_on_query = 2;
    config.probe_interval_us = 10'000'000;
    config.sleep_us = 0;
    AdaptiveWaiter final(t.slot, config, {&t, Script::query});
    CHECK(final.wait_until(1, 20'000) == WaitStatus::Ready);
    CHECK(final.diagnostics().stage4_hits == 1);
    CHECK(final.diagnostics().probes == 2);
}

void busy_delay_us(U64 us) {
    const auto target = std::chrono::steady_clock::now() + std::chrono::microseconds(us);
    while (std::chrono::steady_clock::now() < target) {
        std::this_thread::yield();
    }
}

void stress() {
    constexpr U64 rounds = 50'000;
    constexpr U64 base = largest - rounds / 2;
    DoorbellSlot slot;
    slot.publish(base, 0);
    alignas(64) std::atomic<U64> request{0};
    AdaptiveWaiter waiter(slot);
    std::thread producer([&] {
        for (U64 i = 1; i <= rounds; ++i) {
            await_request(request, i);
            switch (i % 4) {
            case 0: break;
            case 1: busy_delay_us(50); break;
            case 2: busy_delay_us(250); break;
            case 3:
                std::this_thread::yield();
                if (i % 512 == 3) {
                    std::this_thread::sleep_for(2ms);
                } else {
                    busy_delay_us((i * 137) % 181);
                }
                break;
            }
            slot.publish(base + i, value_for(i));
        }
    });
    for (U64 i = 1; i <= rounds; ++i) {
        request.store(i, std::memory_order_release);
        request.notify_one();
        CHECK(waiter.wait_until(base + i, 2'000'000) == WaitStatus::Ready);
        CHECK(slot.payload.load(std::memory_order_relaxed) == value_for(i));
    }
    producer.join();
    const auto d = waiter.diagnostics();
    CHECK(d.latency.count == rounds && d.timeouts == 0 && d.errors == 0);
    CHECK(d.stage1_hits + d.stage2_hits + d.stage3_hits + d.stage4_hits == rounds);
    std::cout << rounds << " payloads verified, false timeouts " << d.timeouts
              << ", stage hits " << d.stage1_hits << '/' << d.stage2_hits << '/'
              << d.stage3_hits << '/' << d.stage4_hits << '\n';
}

} // namespace

int main(int argc, char** argv) {
    struct Test { std::string_view name; void (*run)(); };
    constexpr Test tests[] = {
        {"immediate", immediate}, {"timeout", timeout}, {"sequence", sequence},
        {"histogram", histogram}, {"backoff", backoff}, {"probes", probes},
        {"deadline", deadline}, {"fallback", fallback}, {"transitions", transitions},
        {"stress", stress}
    };
    for (const auto& test : tests) {
        if (argc == 2 && test.name == argv[1]) {
            test.run();
            return EXIT_SUCCESS;
        }
    }
    return EXIT_FAILURE;
}
