#include "tier_route_trace/trv2.hpp"
#include <cassert>
#include <cstddef>
#include <vector>

using namespace tier_route_trace;

static std::vector<std::byte> make_trace() {
    MemorySink sink;
    {
        TraceRecorder recorder(Metadata{1, 4, 2, 0}, sink, 32, 4);
        const std::uint32_t ids[] = {1, 3};
        const float weights[] = {0.2f, 0.8f};
        assert(recorder.record_event(Phase::prefill, 0, 0, 0, ids, weights));
        recorder.stop();
    }
    return sink.storage();
}

int main() {
    const auto original = make_trace();
    assert(original.size() > 80);
    auto corrupted = original;
    corrupted[64] ^= std::byte{0x40};
    TraceReader bad_checksum(corrupted);
    assert(!bad_checksum.valid());
    assert(bad_checksum.error() == ReaderError::chunk_checksum);
    auto malformed = original;
    malformed[72] = std::byte{0x7f};
    const std::uint32_t payload_size = static_cast<std::uint32_t>(malformed[48]) |
                                       (static_cast<std::uint32_t>(malformed[49]) << 8u) |
                                       (static_cast<std::uint32_t>(malformed[50]) << 16u) |
                                       (static_cast<std::uint32_t>(malformed[51]) << 24u);
    const auto payload = std::span<const std::byte>(malformed).subspan(72, payload_size);
    const auto rewrite_u32 = [&](std::size_t offset, std::uint32_t value) {
        for (unsigned i = 0; i != 4; ++i) malformed[offset + i] = static_cast<std::byte>((value >> (8u * i)) & 0xffu);
    };
    rewrite_u32(64, crc32c(payload));
    rewrite_u32(68, fnv1a32(payload));
    TraceReader malformed_reader(malformed);
    TraceEvent malformed_event;
    assert(malformed_reader.valid());
    assert(!malformed_reader.next(malformed_event));
    assert(malformed_reader.error() == ReaderError::malformed_payload);
    auto truncated = original;
    truncated.resize(truncated.size() - 3);
    TraceReader bad_truncation(truncated);
    assert(!bad_truncation.valid());
    assert(bad_truncation.error() == ReaderError::truncated_chunk);
    truncated.resize(10);
    TraceReader too_small(truncated);
    assert(too_small.error() == ReaderError::too_small);
    return 0;
}
