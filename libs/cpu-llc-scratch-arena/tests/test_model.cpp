#include "check.hpp"
#include "llc_scratch/pool.hpp"

#include <algorithm>
#include <cstdint>
#include <random>

namespace test {

// Compare with an independent cursor rounded using integer division. Nested
// calls receive a copy and discard it when their frame goes out of scope.
void walk(llc_scratch::ScratchArena& arena, std::uintptr_t base, std::size_t cursor,
          unsigned depth, std::mt19937& random) {
    for (int operation = 0; operation < 12; ++operation) {
        if (depth && random() % 5 == 0) {
            llc_scratch::ScratchFrame frame(arena);
            test::walk(arena, base, cursor, depth - 1, random);
        } else {
            const std::size_t alignment = std::size_t{64} << (random() % 7);
            const std::size_t bytes = 1 + random() % 273;
            const auto start = ((cursor + alignment - 1) / alignment) * alignment;
            const auto block = arena.alloc<std::byte>(bytes, alignment);
            if (start + bytes <= arena.capacity()) {
                CHECK(block);
                CHECK(reinterpret_cast<std::uintptr_t>(block.data) == base + start);
                std::fill_n(block.data, bytes, std::byte{0x5a});
                cursor = start + bytes;
            } else {
                CHECK(!block && block.error == llc_scratch::ScratchError::exhausted);
            }
        }
        CHECK(arena.used() == cursor);
    }
}

} // namespace test

int main() {
    llc_scratch::PerCoreScratchPool pool(1, 8191);
    auto& arena = pool.worker(0);
    const auto base = reinterpret_cast<std::uintptr_t>(arena.alloc<std::byte>(1).data);
    CHECK(base != 0);
    std::mt19937 random(527);
    for (int round = 0; round < 128; ++round) {
        CHECK(arena.reset_round() == llc_scratch::ScratchError::none);
        test::walk(arena, base, 0, 4, random);
        CHECK(arena.check_integrity() == llc_scratch::ScratchError::none);
    }
}
