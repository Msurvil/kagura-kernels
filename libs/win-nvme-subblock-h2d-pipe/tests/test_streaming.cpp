#include "support.hpp"

using namespace test;
using namespace std::chrono_literals;

int main() {
    constexpr std::size_t length = 8 * default_chunk_size - 83;
    const auto bytes = pattern(length + 35);
    StreamingOverlapPipeline ordered(MemorySource{bytes, {2, 100us, 300us}}, {8});
    for (int repeat = 0; repeat < 12; ++repeat) {
        Reassembly destination(35, length);
        auto id = ordered.try_submit(35, length, Reassembly::copy, &destination);
        destination.verify(id, ordered.wait_request(id), bytes);
        const std::vector<std::uint64_t> expected{1, 2, 3, 0, 4, 5, 6, 7};
        CHECK(destination.order == expected);
    }

    // Exercise wraparound, arbitrary sector multiples and an unpadded EOF.
    for (auto chunk : {min_chunk_size, 21 * sector_size, default_chunk_size, max_chunk_size}) {
        StreamingOverlapPipeline pipe(MemorySource{bytes}, {8, chunk});
        for (std::size_t start : {0u, 1u, 4017u, 4095u, 4096u, 102391u}) {
            Reassembly destination(start, bytes.size() - start, chunk);
            auto id = pipe.try_submit(start, bytes.size() - start, Reassembly::copy, &destination);
            destination.verify(id, pipe.wait_request(id), bytes);
            CHECK(std::is_sorted(destination.order.begin(), destination.order.end()));
        }
    }
}
