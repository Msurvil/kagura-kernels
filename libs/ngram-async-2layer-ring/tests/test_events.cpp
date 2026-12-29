#include "check.hpp"
#include <ngram/ring.hpp>

#include <array>
#include <atomic>
#include <limits>
#include <thread>

using namespace ngram;

int main() {
    Event empty;
    CHECK(!empty.signal() && !empty.ready() && !empty.wait());
    SimBackend sim;
    TwoLayerPrefetchRing ring(sim, 3, 1);
    auto a = ring.try_read(0).value();
    auto b = ring.try_read(1).value();
    auto c = ring.try_read(2).value();
    const std::array<Event, 3> events{a.done, b.done, c.done};
    CHECK(!sim.wait_any({}) && !sim.wait_any(events));
    CHECK(a.done.signal(25) && b.done.signal(7));
    CHECK(!b.done.signal(2));
    CHECK(sim.wait_any(events) && sim.now() == 7);
    CHECK(!a.done.ready() && b.done.ready() && !c.done.ready());
    CHECK(!c.done.wait() && sim.now() == 7);
    constexpr auto last = std::numeric_limits<Tick>::max();
    CHECK(!c.done.signal(last) && !sim.advance(last));
    CHECK(c.done.signal(last - 7));
    CHECK(a.done.wait() && sim.now() == 25);
    CHECK(c.done.wait() && sim.now() == last);
    CHECK(!sim.advance(1) && sim.advance(0));
    CHECK(ring.flush() == 3);

    CpuBackend cpu;
    TwoLayerPrefetchRing live(cpu, 3, 8);
    auto job = live.try_read(0).value();
    CHECK(!job.done.signal(1) && !job.done.ready());
    CHECK(!cpu.wait_any(events));
    int payload = 0;
    std::atomic<int> winners{0};
    std::array<std::jthread, 6> waiters;
    for (auto& t : waiters) {
        t = std::jthread([&] {
            CHECK(job.done.wait());
            CHECK(payload == 99);
        });
    }
    payload = 99;
    std::array<std::jthread, 8> racers;
    for (auto& t : racers) {
        t = std::jthread([&] { if (job.done.signal()) { ++winners; } });
    }
    for (auto& t : racers) { t.join(); }
    for (auto& t : waiters) { t.join(); }
    CHECK(winners == 1);
    CHECK(live.discard(0));
    CHECK(job.done.wait() && !job.done.signal());
}
