#include "tier_route_trace/trv2.hpp"
#include <cassert>
#include <cstdio>

using namespace tier_route_trace;

int main() {
    const char* path = "trv2_test_trace.bin";
    {
        TraceRecorder recorder(Metadata{1, 4, 1, 0}, path, 32, 4);
        const std::uint32_t id[] = {3};
        const float weight[] = {0.75f};
        assert(recorder.record_event(Phase::decode, 9, 0, 2, id, weight));
        recorder.stop();
        assert(recorder.good());
    }
    auto reader = TraceReader::from_file(path);
    assert(reader.has_value());
    assert(reader->valid());
    TraceEvent event;
    assert(reader->next(event));
    assert(event.expert_ids[0] == 3);
    assert(!reader->next(event));
    std::remove(path);
    return 0;
}
