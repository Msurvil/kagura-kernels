#include "check.hpp"
#include "llc_scratch/pool.hpp"

#include <array>
#include <limits>
#include <stdexcept>

int main() {
    using namespace llc_scratch;
    constexpr auto maximum = (std::numeric_limits<std::size_t>::max)();
    constexpr std::array<CoreLocation, 1> one{{{0, 0}}};
    CHECK(test::throws<std::invalid_argument>([] { PerCoreScratchPool pool(0, 8); }));
    CHECK(test::throws<std::invalid_argument>([&] { PerCoreScratchPool pool(one, 0); }));
    CHECK(test::throws<std::invalid_argument>([] {
        PerCoreScratchPool pool(std::span<const CoreLocation>{}, 8);
    }));
    CHECK(test::throws<std::length_error>([&] { PerCoreScratchPool pool(one, maximum); }));
    CHECK(test::throws<std::length_error>([&] { PerCoreScratchPool pool(maximum, 8); }));

    PerCoreScratchPool pool(one, 65);
    CHECK(test::throws<std::out_of_range>([&] { (void)pool.worker(1); }));
    CHECK(test::throws<std::out_of_range>([&] { (void)pool.worker(maximum); }));
    auto& arena = pool.worker(0);
    CHECK(arena.alloc<int>(0).error == ScratchError::invalid_count);
    for (auto alignment : {0u, 3u, 96u, 8192u}) {
        CHECK(arena.alloc<std::byte>(4, alignment).error == ScratchError::invalid_alignment);
    }
    CHECK(arena.alloc<double>(maximum / sizeof(double) + 1).error == ScratchError::size_overflow);
    CHECK(arena.alloc<char>(maximum).error == ScratchError::exhausted);
    CHECK(arena.used() == 0);
    auto first = arena.alloc<char>(1);
    CHECK(first);
    first.data[0] = 42;
    CHECK(arena.alloc<char>(1, 4096).error == ScratchError::exhausted);
    CHECK(arena.alloc<char>(2).error == ScratchError::exhausted);
    CHECK(arena.used() == 1);
    auto last = arena.alloc<char>(1);
    CHECK(last);
    last.data[0] = 43;
    const auto failed = arena.alloc<char>(1);
    CHECK(!failed && !failed.data && failed.error == ScratchError::exhausted);
    CHECK(arena.used() == 65);
    CHECK(first.data[0] == 42 && last.data[0] == 43);
    CHECK(arena.reset_round() == ScratchError::none);
    CHECK(arena.reset_round() == ScratchError::none);
    CHECK(arena.used() == 0);
}
