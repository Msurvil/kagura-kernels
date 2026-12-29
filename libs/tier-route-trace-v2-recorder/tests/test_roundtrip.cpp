#include "tier_route_trace/trv2.hpp"
#include <cassert>
#include <cmath>
#include <cstddef>
#include <vector>

using namespace tier_route_trace;

int main() {
    Metadata metadata{2, 16, 3, 7};
    MemorySink sink;
    {
        TraceRecorder recorder(metadata, sink, 256, 8);
        for (std::uint32_t n = 0; n < 17; ++n) {
            const std::uint32_t ids[] = {n % 16u, (n * 3u + 1u) % 16u, (n * 5u + 2u) % 16u};
            const float weights[] = {0.125f + n * 0.001f, 0.5f, 0.9999f};
            assert(recorder.record_event(n & 1u ? Phase::decode : Phase::prefill, n / 2, n % 2,
                                         n, ids, weights));
        }
        recorder.stop();
        assert(recorder.recorded_events() == 17);
        assert(recorder.dropped_events() == 0);
    }
    TraceReader reader(sink.data());
    assert(reader.valid());
    assert(reader.metadata().num_layers == 2);
    assert(reader.frame_count() >= 3);
    assert(reader.event_count() == 17);
    TraceEvent event;
    std::uint32_t count = 0;
    while (reader.next(event)) {
        assert(event.step_index == count / 2);
        assert(event.layer_index == count % 2);
        assert(event.expert_ids[0] == count % 16u);
        assert(std::fabs(event.gate_weights[0] - (0.125f + count * 0.001f)) <= 1.0e-4f + 2.0e-5f);
        ++count;
    }
    assert(count == 17);
    assert(reader.seek_frame(1));
    assert(reader.next(event));
    assert(event.step_index <= 8);
    return 0;
}
