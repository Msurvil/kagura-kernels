#include "memory.hpp"

using namespace test;

int main() {
    auto options = settings();
    options.checkpoint_bytes = 65537;
    for (const auto slots : {2, 3, 4, 17, 64}) {
        for (const auto size : {257, 4096, 32771, 131072}) {
            options.buffer_count = slots;
            options.buffer_size = size;
            detail::Pool pool(options);
            for (std::size_t i = 0; i < pool.count(); ++i) {
                const auto span = pool.buffer(i);
                CHECK(span.size() == options.buffer_size);
                CHECK(reinterpret_cast<std::uintptr_t>(span.data()) % detail::alignment == 0);
                if (i) CHECK(pool.buffer(i - 1).data() + span.size() <= span.data());
            }
            Memory io(300019);
            io.read_limit = 211;
            io.write_limit = 37;
            const auto result = detail::pump(io, pool, io.source.size(), options.checkpoint_bytes, {});
            CHECK(!result.paused && result.offset == io.source.size());
            CHECK(io.commits == 5 && io.last == result.digest);
            CHECK(io.read_at == io.source.size() && io.written == io.destination.size());
            CHECK(io.source == io.destination && hash(io.source) == result.digest);
        }
    }

    // A checkpoint interval wider than 32 bits must not truncate to zero.
    Memory empty(0);
    detail::Pool pool(settings());
    const auto result = detail::pump(empty, pool, 0, 1ULL << 34, {});
    CHECK(result.digest == Sha256{}.digest() && empty.commits == 0);
    Memory io(192);
    const auto single = detail::pump(io, pool, 192, 1ULL << 34, {});
    CHECK(single.digest == hash(io.source) && io.commits == 1);
}
