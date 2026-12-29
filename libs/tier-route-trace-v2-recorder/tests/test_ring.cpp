#include "tier_route_trace/trv2.hpp"
#include <atomic>
#include <cassert>
#include <cstdint>
#include <thread>

using namespace tier_route_trace;

int main() {
    Metadata metadata{4, 32, 4, 0};
    MemorySink sink;
    TraceRecorder recorder(metadata, sink, 4096, 128);
    const std::uint32_t ids[] = {0, 1, 2, 3};
    const float weights[] = {0.1f, 0.2f, 0.3f, 0.4f};
    constexpr std::uint32_t count = 10000;
    std::atomic<std::uint32_t> accepted{0};
    std::thread producer([&] {
        for (std::uint32_t i = 0; i < count; ++i) {
            if (recorder.record_event(i & 1u ? Phase::decode : Phase::prefill, i, i % 4, i,
                                      ids, weights)) {
                accepted.fetch_add(1, std::memory_order_relaxed);
            }
        }
    });
    producer.join();
    recorder.stop();
    assert(recorder.recorded_events() == accepted.load());
    assert(recorder.recorded_events() + recorder.dropped_events() == count);
    TraceReader reader(sink.data());
    assert(reader.valid());
    assert(reader.event_count() == accepted.load());
    return 0;
}
