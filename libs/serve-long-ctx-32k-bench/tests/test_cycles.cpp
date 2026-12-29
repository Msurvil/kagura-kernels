#include "check.hpp"
#include "longctx/arena.hpp"

#include <algorithm>
#include <array>

using namespace longctx;

int main() {
    constexpr std::size_t dim = 5, per_slab = 7, limit = 131072;
    constexpr std::size_t page = dim * 2 * 64 * sizeof(float);
    ElasticKvArena arena(dim, per_slab);
    const std::array<float, dim> marker{13, -3, 2, 1, 8};
    std::uint64_t allocated = 0, reclaimed = 0;
    std::size_t reserved = 0, peak = 0;
    for (int cycle = 0; cycle < 20; ++cycle) {
        arena.create(1);
        std::size_t last = 0;
        for (std::size_t tokens : {1024, 32768, 131072, 1025, 65537, 63, 65, 0, 131072}) {
            arena.resize(1, tokens);
            const auto pages = (tokens + 63) / 64;
            const auto needed = (pages + per_slab - 1) / per_slab * per_slab * page;
            if (needed > reserved) {
                allocated += needed - reserved;
                reserved = needed;
            }
            peak = std::max(peak, reserved);
            const auto returned = arena.compact();
            CHECK(returned == reserved - needed);
            reclaimed += returned;
            reserved = needed;
            const auto s = arena.stats();
            CHECK(s.live_tokens == tokens && s.live_pages == pages);
            CHECK(s.peak_bytes == peak && s.reserved_bytes == reserved);
            CHECK(s.allocated_bytes == allocated && s.reclaimed_bytes == reclaimed);
            CHECK(s.allocated_bytes - s.reclaimed_bytes == s.reserved_bytes);
            if (tokens > last) {
                auto view = arena.read(1);
                for (auto t = last; t < tokens;) {
                    const auto p = view.page(t / 64);
                    for (auto i = (t % 64) * dim; i < p.keys.size(); ++i) {
                        CHECK(p.keys[i] == 0 && p.values[i] == 0);
                    }
                    t = t / 64 * 64 + p.tokens;
                }
            }
            if (tokens && last) CHECK(arena.read(1).page(0).keys[0] == marker[0]);
            if (tokens) {
                arena.write(1, 0, marker, marker);
                arena.write(1, tokens - 1, marker, marker);
            }
            last = tokens;
        }
        CHECK(last == limit);
        arena.drain();
        arena.drain();
        reclaimed += reserved;
        reserved = 0;
        const auto s = arena.stats();
        CHECK(!s.live_pages && !s.live_tokens && !s.sequences && !s.reserved_bytes);
        CHECK(s.allocated_bytes == s.reclaimed_bytes && s.allocated_bytes == allocated);
        CHECK(s.reclaimed_bytes == reclaimed && s.peak_bytes == peak);
    }
}
