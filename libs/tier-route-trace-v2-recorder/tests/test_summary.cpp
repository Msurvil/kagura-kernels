#include "tier_route_trace/trv2.hpp"
#include <cassert>
#include <cmath>

using namespace tier_route_trace;

int main() {
    MemorySink sink;
    {
        TraceRecorder recorder(Metadata{2, 4, 2, 0}, sink, 64, 16);
        const std::uint32_t a[] = {0, 1};
        const std::uint32_t b[] = {2, 3};
        const float w[] = {0.5f, 0.5f};
        for (int i = 0; i < 4; ++i) {
            assert(recorder.record_event(Phase::prefill, 0, 0, static_cast<std::uint32_t>(i), a, w));
            assert(recorder.record_event(Phase::decode, 1, 1, static_cast<std::uint32_t>(i), b, w));
        }
        recorder.stop();
    }
    TraceReader reader(sink.data());
    const Summary summary = reader.summarize();
    assert(summary.total_events == 8);
    assert(summary.prefill_events == 4);
    assert(summary.decode_events == 4);
    assert(summary.top_k_frequency[0] == 4);
    assert(summary.top_k_frequency[3] == 4);
    assert(std::fabs(summary.layer_entropy[0] - 1.0) < 1.0e-12);
    assert(std::fabs(summary.layer_entropy[1] - 1.0) < 1.0e-12);
    return 0;
}
