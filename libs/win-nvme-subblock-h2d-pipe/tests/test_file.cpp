#include "support.hpp"

#include <stdexcept>

using namespace test;

int main() {
    constexpr std::size_t chunk = 17 * sector_size;
    const auto bytes = pattern(6 * 1024 * 1024 + 157);
    TempFile file(bytes);
    StreamingOverlapPipeline native(file.path, {8, chunk});
    StreamingOverlapPipeline memory(MemorySource{bytes}, {8, chunk});

    // Both readers see the identical unaligned file, including its last byte.
    for (std::size_t start : {0u, 1u, 4095u, 4097u, 307017u}) {
        const auto length = bytes.size() - start;
        Reassembly a(start, length, chunk);
        Reassembly b(start, length, chunk);
        const auto first = native.try_submit(start, length, Reassembly::copy, &a);
        const auto second = memory.try_submit(start, length, Reassembly::copy, &b);
        a.verify(first, native.wait_request(first), bytes);
        b.verify(second, memory.wait_request(second), bytes);
        CHECK(a.output == b.output);
    }

    for (auto* pipe : {&native, &memory}) {
        const auto last = pipe->try_submit(bytes.size() - 1, 1, discard);
        const auto truncated = pipe->try_submit(bytes.size() - 1, 2, discard);
        const auto missing = pipe->try_submit(bytes.size() + sector_size, 1, discard);
        // Truncating the native file offset to 32 bits would read valid data.
        const auto high = pipe->try_submit((std::uint64_t{1} << 32) + 7, 53, discard);
        CHECK(pipe->wait_request(high).status == Status::short_read);
        CHECK(pipe->wait_request(missing).status == Status::short_read);
        CHECK(pipe->wait_request(truncated).status == Status::short_read);
        CHECK(pipe->wait_request(last).status == Status::ok);
    }
    expect_error<std::overflow_error>([&] {
        (void)native.try_submit(std::uint64_t{1} << 63, 1, discard);
    });
    expect_error<std::system_error>([&] {
        StreamingOverlapPipeline absent(file.path / "missing-file");
    });
}
