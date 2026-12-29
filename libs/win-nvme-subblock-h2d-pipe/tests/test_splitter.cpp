#include "support.hpp"

#include <limits>
#include <stdexcept>

using namespace test;

static void check_range(std::uint64_t start, std::uint64_t length, std::size_t chunk) {
    SubblockSplitter cursor(start, length, chunk);
    const auto end = start + length;
    auto position = start - start % sector_size;
    std::uint64_t copied = 0;
    std::uint64_t blocks = 0;
    Subblock b{};
    while (cursor.next(b)) {
        CHECK(b.index == blocks++);
        CHECK(b.read_offset == position);
        CHECK(b.read_offset % sector_size == 0 && b.read_size % sector_size == 0);
        CHECK(b.read_size > 0 && b.read_size <= chunk);
        CHECK(cursor.remaining() + blocks == cursor.count());
        CHECK(cursor.remaining() == 0 || b.read_size == chunk);
        CHECK(b.slice_offset < sector_size);
        CHECK(b.slice_offset + b.slice_size <= b.read_size);
        CHECK(b.request_offset == copied && b.slice_size != 0);
        CHECK(position + b.slice_offset == start + copied);
        position += b.read_size;
        copied += b.slice_size;
        CHECK(start + copied == std::min(end, position));
    }
    CHECK(!cursor.next(b));
    CHECK(copied == length);
    CHECK(blocks == cursor.count());
    if (length != 0) {
        CHECK(position >= end && position - end < sector_size);
    }
}

int main() {
    CHECK(default_chunk_size == 524288);
    for (auto chunk : {min_chunk_size, 17 * sector_size, default_chunk_size, max_chunk_size}) {
        for (std::size_t prefix = 0; prefix < sector_size; ++prefix) {
            const auto start = (std::uint64_t{1} << 33) + prefix;
            for (auto length : {std::size_t{0}, std::size_t{1}, sector_size - prefix,
                                sector_size + 1, chunk - prefix, chunk - prefix + 1,
                                2 * chunk + 19}) {
                check_range(start, length, chunk);
            }
        }
    }
    constexpr auto limit = std::numeric_limits<std::uint64_t>::max();
    check_range(limit, 0, min_chunk_size);
    check_range(limit - 8190, 4095, max_chunk_size);
    SubblockSplitter huge(1, limit - sector_size);
    CHECK(huge.count() == (std::uint64_t{1} << 45));
    expect_error<std::overflow_error>([&] { SubblockSplitter cursor(limit - 7, 9); });
    expect_error<std::overflow_error>([&] { SubblockSplitter cursor(limit - 7, 7); });
    for (auto chunk : {std::size_t{0}, min_chunk_size - 1, default_chunk_size + 1,
                       max_chunk_size + sector_size}) {
        expect_error<std::invalid_argument>([&] { SubblockSplitter cursor(0, 0, chunk); });
    }
}
