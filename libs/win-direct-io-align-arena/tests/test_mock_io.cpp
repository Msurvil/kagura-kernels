#include "io_fixture.hpp"

using namespace direct_io;

int main() {
    auto data = fixture::contents();
    data.resize(data.size() - 137);
    const auto read = [&](std::uint64_t offset, std::span<std::byte> target) -> std::size_t {
        if (offset >= data.size()) {
            return 0;
        }
        const auto start = static_cast<std::size_t>(offset);
        const auto count = std::min(target.size(), data.size() - start);
        std::copy_n(data.data() + start, count, target.data());
        return count;
    };
    for (auto sector : {512u, 4096u}) {
        fixture::check_reads(data, sector, read);
        AlignedIoArena arena(4096, 1);
        auto view = DirectSlicePlanner::try_acquire(arena, data.size() - 50, 50, sector);
        CHECK(view);
        const auto received = read(view.aligned_offset(), view.raw());
        CHECK(received == view.raw_len() - 137);
        CHECK(view.payload_available(received));
        CHECK(!view.payload_available(received - 1));
        CHECK(!view.payload_available(view.raw_len() + 1));
        view.reset();

        // Reuse the same bytes with a request straddling EOF.
        auto truncated = DirectSlicePlanner::try_acquire(arena, data.size() - 50, 51, sector);
        CHECK(truncated);
        CHECK(!truncated.payload_available(read(truncated.aligned_offset(), truncated.raw())));
        truncated.reset();
        auto beyond = DirectSlicePlanner::try_acquire(arena, data.size() + 137, 5, sector);
        CHECK(beyond);
        CHECK(!beyond.payload_available(read(beyond.aligned_offset(), beyond.raw())));
    }
}
