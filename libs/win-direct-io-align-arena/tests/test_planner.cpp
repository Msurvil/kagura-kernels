#include "check.hpp"
#include "direct_io/direct_slice_planner.hpp"

#include <cstdint>
#include <limits>

using namespace direct_io;

void expect(std::uint64_t offset, std::uint64_t length, std::uint64_t sector,
            std::uint64_t start, std::uint64_t bytes, std::uint64_t head, std::uint64_t tail) {
    const auto read = DirectSlicePlanner::plan(offset, length, sector);
    CHECK(read && read.error == SliceError::none);
    CHECK(read.aligned_offset == start && read.aligned_length == bytes);
    CHECK(read.head_pad == head && read.tail_pad == tail);
    CHECK(read.payload_len == length);
    CHECK(read.aligned_offset % sector == 0 && read.aligned_length % sector == 0);
    CHECK(read.head_pad + read.payload_len + read.tail_pad == read.aligned_length);
}

int main() {
    expect(0, 0, 4096, 0, 0, 0, 0);
    expect(12345, 0, 512, 12288, 0, 0, 0);
    expect(0, 1, 4096, 0, 4096, 0, 4095);
    expect(4095, 1, 4096, 0, 4096, 4095, 0);
    expect(4095, 2, 4096, 0, 8192, 4095, 4095);
    expect(8192, 8192, 4096, 8192, 8192, 0, 0);
    expect(1023, 514, 512, 512, 1536, 511, 511);
    expect(513, 511, 512, 512, 512, 1, 0);
    CHECK(DirectSlicePlanner::plan(512, 1).aligned_length == 4096);

    constexpr auto wide = std::uint64_t{1} << 42;
    expect(wide + 3, wide + 1, 4096, wide, wide + 4096, 3, 4092);
    constexpr auto max = std::numeric_limits<std::uint64_t>::max();
    for (auto sector : {512u, 4096u}) {
        const auto last = max - (sector - 1);
        expect(max, 0, sector, last, 0, 0, 0);
        expect(0, last, sector, 0, last, 0, 0);
        expect(last - 1, 1, sector, last - sector, sector, sector - 1, 0);
        CHECK(DirectSlicePlanner::plan(last, 1, sector).error == SliceError::overflow);
        CHECK(DirectSlicePlanner::plan(max, 1, sector).error == SliceError::overflow);
        CHECK(DirectSlicePlanner::plan(2, max, sector).error == SliceError::overflow);
        CHECK(DirectSlicePlanner::plan(0, max, sector).error == SliceError::overflow);
    }
    for (auto sector : {0u, 1u, 256u, 511u, 513u, 1024u, 2048u, 8192u}) {
        CHECK(DirectSlicePlanner::plan(0, 0, sector).error == SliceError::invalid_sector);
        CHECK(DirectSlicePlanner::plan(1, 1, sector).error == SliceError::invalid_sector);
    }
}
