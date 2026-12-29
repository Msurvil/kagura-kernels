#include "check.hpp"
#include <ngram/ring.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <thread>

using namespace ngram;

namespace {

constexpr std::size_t streams = 2;
constexpr Layer steps = 12000;
constexpr std::size_t max_depth = 11;

std::byte pattern(Layer layer) {
    return static_cast<std::byte>((layer * 133U + layer / 251U) & 255U);
}

template<class Claim>
auto acquire(Claim claim) {
    for (;;) {
        if (auto work = claim()) {
            return *work;
        }
        std::this_thread::yield();
    }
}

void stress(std::size_t depth) {
    CpuBackend backend;
    TwoLayerPrefetchRing ring(backend, depth, 128);
    std::array<std::atomic<Layer>, max_depth> owner{};
    std::array<std::jthread, 3 * streams> workers;
    for (Layer stream = 0; stream < streams; ++stream) {
        workers[3 * stream] = std::jthread([&, stream] {
            for (Layer n = 0; n < steps; ++n) {
                const auto layer = n * streams + stream + 1;
                auto r = acquire([&] { return ring.try_read(layer); });
                CHECK(owner[r.slot].exchange(layer) == 0);
                std::fill(r.host.begin(), r.host.end(), pattern(layer));
                CHECK(r.done.signal());
                CHECK(!r.done.signal());
            }
        });
        workers[3 * stream + 1] = std::jthread([&, stream] {
            for (Layer n = 0; n < steps; ++n) {
                const auto layer = n * streams + stream + 1;
                auto s = acquire([&] { return ring.try_stage(layer); });
                CHECK(owner[s.slot].load() == layer);
                CHECK(std::all_of(s.host.begin(), s.host.end(),
                                  [layer](auto b) { return b == pattern(layer); }));
                std::copy(s.host.begin(), s.host.end(), s.device.begin());
                CHECK(s.done.signal());
            }
        });
        workers[3 * stream + 2] = std::jthread([&, stream] {
            ComputeDoneEvent previous;
            for (Layer n = 0; n < steps; ++n) {
                const auto layer = n * streams + stream + 1;
                auto c = acquire([&] { return ring.try_consume(layer); });
                CHECK(!previous.signal());
                CHECK(owner[c.slot].load() == layer);
                if ((n % 7) == 0) {
                    std::this_thread::yield();
                }
                CHECK(std::all_of(c.device.begin(), c.device.end(),
                                  [layer](auto b) { return b == pattern(layer); }));
                CHECK(owner[c.slot].exchange(0) == layer);
                previous = c.done;
                CHECK(c.done.signal());
            }
        });
    }

    for (auto& w : workers) { w.join(); }
    const auto m = ring.metrics();
    CHECK(m.occupied == 0 && m.consumptions == streams * steps);
    for (const auto& value : owner) { CHECK(value == 0); }
}

} // namespace

int main() {
    stress(3);
    stress(max_depth);
}
