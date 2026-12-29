// SPDX-License-Identifier: MIT
#include <timing_wheel/timing_wheel.hpp>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using timing_wheel::TimerHandle;
using timing_wheel::TimingWheel;
using Tick = TimingWheel::tick_type;
using Tag = TimingWheel::tag_type;
using Event = std::pair<Tick, Tag>;
using Events = std::vector<Event>;

std::size_t fuzz_step = 0;

[[noreturn]] void fail(const char* expression, int line) {
    std::cerr << "Line " << line << " failed " << expression;
    if (fuzz_step != 0) {
        std::cerr << " at step " << fuzz_step;
    }
    std::cerr << '\n';
    std::exit(EXIT_FAILURE);
}

#define CHECK(expr) do { if (!(expr)) fail(#expr, __LINE__); } while (false)

void unexpected(Tick, Tag) {
    fail("unexpected callback", __LINE__);
}

void boundaries() {
    constexpr std::array<Tick, 13> delays{
        0, 1, 63, 64, 255, 256, 257, 16'383, 16'384, 16'385, 1'048'575, 1'048'576, 1'048'577
    };
    TimingWheel wheel(delays.size());
    for (auto it = delays.rbegin(); it != delays.rend(); ++it) {
        CHECK(wheel.schedule_after(*it, *it + 10));
    }
    for (Tick tick : delays) {
        CHECK(wheel.verify_invariants());
        CHECK(wheel.next_expiry_tick() == tick);
        if (tick > 0) {
            CHECK(wheel.advance_to(tick - 1, unexpected));
        }
        int calls = 0;
        CHECK(wheel.advance_to(tick, [&](Tick deadline, Tag tag) {
            CHECK(deadline == tick && tag == tick + 10);
            CHECK(wheel.now_tick() == deadline);
            ++calls;
        }));
        CHECK(calls == 1);
        CHECK(wheel.advance_to(tick, unexpected));
    }
    CHECK(wheel.size() == 0 && !wheel.next_expiry_tick());
    CHECK(wheel.verify_invariants());
}

void cancellation() {
    constexpr Tick due = 1'048'576 + 16'384 + 256 + 7;
    TimingWheel wheel(8);
    const auto keep = wheel.schedule_after(due, 1);
    const auto before = wheel.schedule_after(due, 2);
    const auto after = wheel.schedule_after(due, 3);
    CHECK(keep && before && after);
    CHECK(wheel.cancel(before));
    CHECK(!wheel.cancel(before));
    CHECK(wheel.advance_to(1'048'576, unexpected));
    CHECK(wheel.cancel(after));
    CHECK(wheel.schedule_after(due - wheel.now_tick(), 4));
    CHECK(wheel.advance_to(1'048'576 + 16'384, unexpected));
    CHECK(wheel.schedule_after(due - wheel.now_tick(), 5));
    CHECK(wheel.advance_to(due - 1, unexpected));
    CHECK(wheel.schedule_after(1, 6));
    CHECK(wheel.verify_invariants());
    Events fired;
    CHECK(wheel.advance_to(due, [&](Tick tick, Tag tag) { fired.emplace_back(tick, tag); }));
    CHECK((fired == Events{{due, 1}, {due, 4}, {due, 5}, {due, 6}}));
    CHECK(!wheel.cancel(keep));
    CHECK(wheel.verify_invariants());

    TimingWheel single(1);
    const auto old = single.schedule_after(1, 1);
    CHECK(old && single.cancel(old));
    const auto replacement = single.schedule_after(2, 2);
    CHECK(replacement.index == old.index && replacement.generation != old.generation);
    CHECK(!single.cancel(old));
    CHECK(single.advance_to(2, [](Tick t, Tag tag) { CHECK(t == 2 && tag == 2); }));
    const auto latest = single.schedule_after(0, 3);
    CHECK(latest.index == replacement.index && latest.generation != replacement.generation);
    CHECK(!single.cancel(replacement) && !single.cancel(old));
    CHECK(single.cancel(latest));
    CHECK(single.verify_invariants());
}

void next_expiry() {
    TimingWheel wheel(8, 17);
    CHECK(!wheel.next_expiry_tick());
    const auto far = wheel.schedule_after(3'000'000, 0);
    const auto a = wheel.schedule_after(16'999, 1);
    const auto b = wheel.schedule_after(16'500, 2);
    const auto c = wheel.schedule_after(16'500, 3);
    CHECK(far && a && b && c);
    CHECK(wheel.next_expiry_tick() == 16'517);
    CHECK(wheel.cancel(b));
    CHECK(wheel.next_expiry_tick() == 16'517);
    CHECK(wheel.cancel(c));
    const auto d = wheel.schedule_after(16'600, 4);
    CHECK(wheel.next_expiry_tick() == 16'617);
    const auto e = wheel.schedule_after(0, 5);
    CHECK(wheel.next_expiry_tick() == 17);
    CHECK(wheel.cancel(e));
    CHECK(wheel.advance_to(16'384, unexpected));
    CHECK(wheel.next_expiry_tick() == 16'617);
    CHECK(wheel.cancel(d));
    CHECK(wheel.next_expiry_tick() == 17'016);
    CHECK(wheel.cancel(a));
    CHECK(wheel.next_expiry_tick() == 3'000'017);
    CHECK(wheel.cancel(far));
    CHECK(!wheel.next_expiry_tick() && wheel.verify_invariants());
}

void burst() {
    constexpr std::size_t n = 100'000;
    constexpr Tick deadline = 1'048'576 + 16'384 + 256 + 1;
    TimingWheel wheel(n);
    std::vector<TimerHandle> handles(n);
    for (std::size_t i = 0; i < n; ++i) {
        handles[i] = wheel.schedule_after(deadline, i);
        CHECK(handles[i]);
    }
    for (std::size_t i = 0; i < n / 2; ++i) {
        CHECK(wheel.cancel(handles[i]));
        CHECK(wheel.next_expiry_tick() == deadline);
    }
    CHECK(wheel.advance_to(deadline - 1, unexpected));
    CHECK(wheel.verify_invariants());
    Tag expected = n / 2;
    CHECK(wheel.advance_to(deadline, [&](Tick tick, Tag tag) {
        CHECK(tick == deadline && tag == expected);
        ++expected;
    }));
    CHECK(expected == n && wheel.size() == 0 && wheel.verify_invariants());
}

void capacity() {
    TimingWheel empty(0);
    CHECK(!empty.schedule_after(0, 1) && !empty.cancel({}));
    CHECK(empty.verify_invariants());
    TimingWheel wheel(2, 42);
    CHECK(!wheel.schedule_after(TimingWheel::max_delay + 1, 1));
    CHECK(!wheel.cancel({0, 1}) && !wheel.cancel({2, 1}));
    const auto first = wheel.schedule_after(0, 1);
    const auto second = wheel.schedule_after(10, 2);
    CHECK(first && second && wheel.size() == wheel.capacity());
    CHECK(!wheel.schedule_after(1, 3));
    CHECK(!wheel.advance_to(41, unexpected) && wheel.now_tick() == 42);
    CHECK(wheel.cancel(first) && wheel.schedule_after(1, 3));
    CHECK(wheel.next_expiry_tick() == 43 && wheel.verify_invariants());
    if constexpr (sizeof(std::size_t) > sizeof(std::uint32_t)) {
        try {
            TimingWheel oversized(static_cast<std::size_t>(std::uint64_t{1} << 32));
            CHECK(false);
        } catch (const std::length_error&) {}
    }
}

void wraparound() {
    constexpr Tick revolution = TimingWheel::max_delay + 1;
    constexpr Tick start = 61 * 1'048'576 + 599;
    TimingWheel wheel(8, start);
    // An almost full revolution lands back in the same top-level digit.
    CHECK(wheel.schedule_after(revolution - 1, 4));
    CHECK(wheel.schedule_after(revolution - start, 2));
    CHECK(wheel.schedule_after(revolution - start + 13, 3));
    CHECK(wheel.schedule_after(2'000'000, 1));
    CHECK(wheel.next_expiry_tick() == start + 2'000'000);
    Events fired;
    CHECK(wheel.advance_to(5 * revolution, [&](Tick tick, Tag tag) {
        fired.emplace_back(tick, tag);
        CHECK(wheel.verify_invariants());
    }));
    CHECK((fired == Events{{start + 2'000'000, 1}, {revolution, 2},
                            {revolution + 13, 3}, {start + revolution - 1, 4}}));
    constexpr auto last = (std::numeric_limits<Tick>::max)();
    CHECK(wheel.advance_to(last - revolution, unexpected));
    CHECK(wheel.schedule_after(revolution - 1, 99));
    CHECK(wheel.advance_to(last - 1, [](Tick t, Tag tag) {
        CHECK(t == (std::numeric_limits<Tick>::max)() - 1 && tag == 99);
    }));
    CHECK(!wheel.schedule_after(2, 0) && wheel.schedule_after(1, last));
    CHECK(wheel.next_expiry_tick() == last);
    CHECK(wheel.advance_to(last, [](Tick t, Tag tag) { CHECK(t == tag); }));
    CHECK(!wheel.schedule_after(1, 0) && wheel.schedule_after(0, last));
    CHECK(wheel.advance_to(last, [](Tick t, Tag tag) { CHECK(t == tag); }));
    CHECK(wheel.verify_invariants());
}

void callbacks() {
    TimingWheel wheel(3);
    const auto first = wheel.schedule_after(256, 1);
    const auto peer = wheel.schedule_after(256, 2);
    CHECK(first && peer && wheel.schedule_after(256, 3));
    Events fired;
    CHECK(wheel.advance_to(600, [&](Tick tick, Tag tag) {
        fired.emplace_back(tick, tag);
        if (tag == 1) {
            CHECK(!wheel.advance_to(700, unexpected));
            CHECK(wheel.schedule_after(0, 4));
            CHECK(!wheel.cancel(first) && wheel.cancel(peer));
            CHECK(wheel.schedule_after(256, 5));
        }
        CHECK(wheel.verify_invariants());
    }));
    CHECK((fired == Events{{256, 1}, {256, 3}, {256, 4}, {512, 5}}));
    CHECK(wheel.now_tick() == 600);
    CHECK(wheel.schedule_after(0, 6) && wheel.schedule_after(0, 7));
    try {
        wheel.advance_to(900, [](Tick, Tag) { throw std::runtime_error("stop"); });
        CHECK(false);
    } catch (const std::runtime_error&) {}
    CHECK(wheel.now_tick() == 600 && wheel.verify_invariants());
    CHECK(wheel.advance_to(900, [](Tick tick, Tag tag) { CHECK(tick == 600 && tag == 7); }));
}

void differential() {
    constexpr std::size_t operations = 50'000;
    constexpr Tick horizon = TimingWheel::max_delay;
    constexpr std::array<Tick, 14> edges{
        0, 1, 2, 255, 256, 257, 16'383, 16'384, 16'385,
        1'048'575, 1'048'576, 1'048'577, horizon - 1, horizon
    };
    std::mt19937_64 random(0x51A7B00FULL);
    Tick now = horizon - 127;
    TimingWheel wheel(512, now);
    std::multimap<Tick, Tag> oracle;
    std::vector<TimerHandle> handles(operations + 1);
    std::vector<TimerHandle> stale;

    auto advance = [&](Tick target) {
        CHECK(wheel.advance_to(target, [&](Tick tick, Tag tag) {
            CHECK(!oracle.empty());
            auto it = oracle.begin();
            CHECK(it->first == tick && it->second == tag && tick <= target);
            CHECK(wheel.now_tick() == tick);
            stale.push_back(handles[tag]);
            oracle.erase(it);
        }));
        CHECK(oracle.empty() || oracle.begin()->first > target);
        now = target;
    };

    for (fuzz_step = 1; fuzz_step <= operations; ++fuzz_step) {
        const auto choice = random() % 100;
        if (choice < 57 || fuzz_step % 5000 < 550) {
            Tick delay = edges[random() % edges.size()];
            switch (random() % 5) {
            case 0: delay = random() % 512; break;
            case 1: delay = random() & horizon; break;
            case 2: delay = random() % 1'100'000; break;
            case 3: if (!oracle.empty()) delay = oracle.begin()->first - now; break;
            default: break;
            }
            const auto handle = wheel.schedule_after(delay, fuzz_step);
            CHECK(static_cast<bool>(handle) == (oracle.size() < wheel.capacity()));
            if (handle) {
                handles[fuzz_step] = handle;
                oracle.emplace(now + delay, fuzz_step);
            }
        } else if (choice < 78 && !oracle.empty()) {
            auto it = oracle.begin();
            if (random() % 3 != 0) {
                std::advance(it, static_cast<std::ptrdiff_t>(random() % oracle.size()));
            }
            const auto handle = handles[it->second];
            CHECK(wheel.cancel(handle));
            stale.push_back(handle);
            oracle.erase(it);
        } else if (choice < 83 && !stale.empty()) {
            CHECK(!wheel.cancel(stale[random() % stale.size()]));
        } else {
            Tick step = random() % 512;
            switch (random() % 10) {
            case 0: step = 0; break;
            case 1: step = random() % 1'100'000; break;
            case 2: step = edges[random() % edges.size()]; break;
            case 3: if (!oracle.empty()) step = oracle.begin()->first - now; break;
            default: break;
            }
            advance(now + step);
        }
        CHECK(wheel.now_tick() == now && wheel.size() == oracle.size());
        const auto next = wheel.next_expiry_tick();
        CHECK(oracle.empty() ? !next : next == oracle.begin()->first);
        if (fuzz_step % 37 == 0) {
            CHECK(wheel.verify_invariants());
        }
    }
    advance(now + horizon);
    CHECK(oracle.empty() && wheel.size() == 0 && wheel.verify_invariants());
}
} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view suite = argv[1];
    if (suite == "boundaries") boundaries();
    else if (suite == "cancellation") cancellation();
    else if (suite == "next_expiry") next_expiry();
    else if (suite == "burst") burst();
    else if (suite == "capacity") capacity();
    else if (suite == "wraparound") wraparound();
    else if (suite == "callbacks") callbacks();
    else if (suite == "differential") differential();
    else return EXIT_FAILURE;
}
