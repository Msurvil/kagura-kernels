#include "tier_route_trace/trv2.hpp"
#include <cassert>
#include <cstddef>

using namespace tier_route_trace;

int main() {
    MemorySink sink;
    TraceRecorder invalid(Metadata{1, 2, static_cast<std::uint16_t>(kMaxTopK + 1), 0}, sink);
    assert(!invalid.good());
    const std::uint32_t ids[] = {0, 2};
    const float weights[] = {0.1f, 0.9f};
    MemorySink valid_sink;
    TraceRecorder recorder(Metadata{1, 2, 2, 0}, valid_sink, 4, 2);
    assert(!recorder.record_event(Phase::prefill, 0, 0, 0, std::span<const std::uint32_t>(ids, 1), weights));
    assert(!recorder.record_event(Phase::prefill, 0, 0, 0, ids, weights));
    assert(!recorder.record_event(Phase::prefill, 0, 1, 0, ids, weights));
    recorder.stop();
    TraceReader empty(std::span<const std::byte>{});
    assert(!empty.valid());
    assert(empty.error() == ReaderError::too_small);
    return 0;
}
