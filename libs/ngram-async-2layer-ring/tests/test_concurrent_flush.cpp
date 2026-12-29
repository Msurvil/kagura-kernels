#include "check.hpp"
#include <ngram/ring.hpp>

#include <algorithm>
#include <array>
#include <barrier>
#include <thread>

using namespace ngram;

int main() {
    CpuBackend backend;
    TwoLayerPrefetchRing ring(backend, 3, 128);
    constexpr unsigned rounds = 6000;
    std::barrier sync(4);
    std::array<std::jthread, 3> workers;

    // Hold one read, one transfer and one consumption. Race all three
    // completions against flush and immediate reuse of the same layer IDs.
    for (unsigned lane = 0; lane < workers.size(); ++lane) {
        workers[lane] = std::jthread([&, lane] {
            for (unsigned round = 0; round < rounds; ++round) {
                const auto tag = static_cast<std::byte>(round & 127U);
                auto r = ring.try_read(lane).value();
                std::fill(r.host.begin(), r.host.end(), tag);
                Event event = r.done;
                std::span<const std::byte> held = r.host;
                if (lane >= 1) {
                    CHECK(r.done.signal());
                    auto s = ring.try_stage(lane).value();
                    std::copy(s.host.begin(), s.host.end(), s.device.begin());
                    event = s.done;
                    held = s.device;
                    if (lane == 2) {
                        CHECK(s.done.signal());
                        auto c = ring.try_consume(lane).value();
                        event = c.done;
                        held = c.device;
                    }
                }
                sync.arrive_and_wait();
                if ((round + lane) % 3 == 0) {
                    std::this_thread::yield();
                }
                CHECK(std::all_of(held.begin(), held.end(), [tag](auto b) { return b == tag; }));
                CHECK(event.signal());
                CHECK(!event.signal());
                sync.arrive_and_wait();
            }
        });
    }
    for (unsigned round = 0; round < rounds; ++round) {
        sync.arrive_and_wait();
        const auto removed = ring.flush();
        CHECK(removed >= 2 && removed <= 3);
        for (Layer layer = 0; layer < 3; ++layer) {
            for (;;) {
                if (auto job = ring.try_read(layer)) {
                    std::fill(job->host.begin(), job->host.end(), std::byte{255});
                    CHECK(job->done.signal());
                    auto stage = ring.try_stage(layer).value();
                    std::fill(stage.device.begin(), stage.device.end(), std::byte{255});
                    CHECK(stage.done.signal());
                    break;
                }
                std::this_thread::yield();
            }
        }
        CHECK(ring.flush() == 3 && ring.metrics().occupied == 0);
        sync.arrive_and_wait();
    }
    for (auto& w : workers) { w.join(); }
    CHECK(ring.metrics().consumptions == rounds);
}
