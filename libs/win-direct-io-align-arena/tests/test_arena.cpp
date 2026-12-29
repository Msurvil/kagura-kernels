#include "check.hpp"
#include "direct_io/aligned_io_arena.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

using namespace direct_io;

static_assert(!std::is_copy_constructible_v<IoLease>);
static_assert(!std::is_copy_assignable_v<IoLease>);
static_assert(std::is_nothrow_move_constructible_v<IoLease>);
static_assert(std::is_nothrow_move_assignable_v<IoLease>);

template<class Exception>
void reject(std::size_t size, std::size_t count) {
    try {
        AlignedIoArena arena(size, count);
    } catch (const Exception&) {
        return;
    }
    CHECK(false);
}

void exercise(std::size_t size) {
    constexpr std::size_t count = 5;
    AlignedIoArena arena(size, count);
    CHECK(arena.block_count() == count);
    CHECK(arena.block_size() == size);

    std::array<IoLease, count> leases;
    std::array<std::uintptr_t, count> addresses{};
    for (std::size_t i = 0; i < count; ++i) {
        CHECK(arena.available() == count - i);
        leases[i] = arena.try_acquire();
        auto& block = leases[i];
        CHECK(block && block.size() == size);
        CHECK(block.data() == block.bytes().data());
        addresses[i] = reinterpret_cast<std::uintptr_t>(block.data());
        CHECK(addresses[i] % 4096 == 0);
        std::fill(block.bytes().begin(), block.bytes().end(), static_cast<std::byte>(i + 1));
    }
    std::sort(addresses.begin(), addresses.end());
    for (std::size_t i = 0; i < count; ++i) {
        CHECK(addresses[i] == addresses.front() + i * size);
        CHECK(leases[i].bytes().front() == static_cast<std::byte>(i + 1));
        CHECK(leases[i].bytes().back() == static_cast<std::byte>(i + 1));
    }
    auto empty = arena.try_acquire();
    CHECK(!empty && empty.data() == nullptr && empty.bytes().empty());
    CHECK(arena.available() == 0);
    auto* recycled = leases[2].data();
    leases[2].reset();
    leases[2].reset();
    CHECK(arena.available() == 1);
    auto next = arena.try_acquire();
    CHECK(next.data() == recycled);
    leases[1] = std::move(next);
    CHECK(!next && leases[1].data() == recycled && arena.available() == 1);
    for (auto& lease : leases) {
        lease.reset();
    }
    CHECK(arena.available() == count);
}

int main() {
    for (auto size : {4096u, 12288u, 65536u, 524288u, 2097152u}) {
        exercise(size);
    }
    reject<std::invalid_argument>(4096, 0);
    for (auto size : {0u, 512u, 4095u, 4097u}) {
        reject<std::invalid_argument>(size, 1);
    }
    reject<std::length_error>(4096, std::numeric_limits<std::size_t>::max());
    reject<std::length_error>(4096, std::numeric_limits<std::ptrdiff_t>::max() / 4096u + 1u);
}
