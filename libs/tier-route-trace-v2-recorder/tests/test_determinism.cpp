#include "tier_route_trace/trv2.hpp"
#include <cassert>

using namespace tier_route_trace;

static std::vector<std::byte> make_trace() {
    MemorySink sink;
    TraceRecorder recorder(Metadata{1, 8, 2, 3}, sink, 128, 4);
    const std::uint32_t ids[] = {2, 5};
    const float weights[] = {0.25f, 0.75f};
    for (std::uint32_t i = 0; i < 12; ++i) {
        assert(recorder.record_event(Phase::prefill, i, 0, i, ids, weights));
    }
    recorder.stop();
    return sink.storage();
}

int main() {
    const auto first = make_trace();
    const auto second = make_trace();
    assert(first == second);
    return 0;
}
