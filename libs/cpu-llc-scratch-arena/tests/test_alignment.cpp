#include "check.hpp"
#include "llc_scratch/pool.hpp"

#include <array>
#include <cstdint>

namespace test {

struct alignas(256) Block {
    std::byte bytes[256];
};

struct alignas(4096) Page {
    std::byte bytes[4096];
};

template<class T>
void aligned(llc_scratch::Allocation<T> allocation, std::size_t boundary) {
    CHECK(allocation);
    CHECK(allocation.error == llc_scratch::ScratchError::none);
    CHECK(reinterpret_cast<std::uintptr_t>(allocation.data) % boundary == 0);
}

} // namespace test

int main() {
    using namespace llc_scratch;
    static_assert(alignof(ScratchArena) == 128 && sizeof(ScratchArena) % 128 == 0);
    const std::array<CoreLocation, 4> locations{{{0, 0}, {0, 1}, {0, 2}, {0, 3}}};
    for (std::size_t capacity : {16384u, 16473u}) {
        PerCoreScratchPool pool(locations, capacity);
        CHECK(pool.stride_bytes() % 4096 == 0);
        std::uintptr_t previous = 0;
        for (std::size_t w = 0; w < pool.size(); ++w) {
            auto& arena = pool.worker(w);
            CHECK(reinterpret_cast<std::uintptr_t>(&arena) % 128 == 0);
            CHECK(arena.capacity() == capacity);
            CHECK(arena.used() == 0);
            auto first = arena.alloc<std::byte>(1);
            test::aligned(first, 4096);
            const auto address = reinterpret_cast<std::uintptr_t>(first.data);
            if (w) {
                CHECK(address - previous == pool.stride_bytes());
                CHECK(address - previous >= capacity + 128);
            }
            previous = address;
            test::aligned(arena.alloc<float>(7), 64);
            CHECK(arena.used() == 64 + sizeof(float) * 7);
            test::aligned(arena.alloc<test::Block>(2, 1), 256);
            for (std::size_t alignment = 1; alignment <= 4096; alignment *= 2) {
                test::aligned(arena.alloc<int>(3, alignment), alignment < 64 ? 64 : alignment);
            }
            CHECK(arena.reset_round() == ScratchError::none);
            CHECK(arena.alloc<char>(1));
            test::aligned(arena.alloc<test::Page>(2), 4096);
            CHECK(arena.used() == 3 * 4096);
            CHECK(arena.reset_round() == ScratchError::none);
            CHECK(arena.alloc<std::byte>(capacity).data == first.data);
            CHECK(arena.check_integrity() == ScratchError::none);
        }
    }
}
