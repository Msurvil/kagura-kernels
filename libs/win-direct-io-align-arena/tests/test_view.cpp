#include "check.hpp"
#include "direct_io/direct_slice_planner.hpp"

#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

using namespace direct_io;

static_assert(!std::is_copy_constructible_v<AlignedSliceView>);
static_assert(!std::is_copy_assignable_v<AlignedSliceView>);
static_assert(std::is_nothrow_move_constructible_v<AlignedSliceView>);
static_assert(std::is_nothrow_move_assignable_v<AlignedSliceView>);

void expect_error(const AlignedSliceView& view, SliceError error) {
    CHECK(!view && view.error() == error);
    CHECK(!view.raw_base() && !view.payload_ptr());
    CHECK(view.raw().empty() && view.payload().empty());
    CHECK(!view.payload_available(0));
}

void exercise(std::size_t sector) {
    AlignedIoArena arena(8192, 2);
    auto first = DirectSlicePlanner::try_acquire(arena, 8192 + sector - 1, 2, sector);
    CHECK(first && first.aligned_offset() == 8192);
    CHECK(first.head_pad() == sector - 1 && first.tail_pad() == sector - 1);
    CHECK(first.raw_len() == 2 * sector && first.payload_len() == 2);
    CHECK(first.raw_base() && reinterpret_cast<std::uintptr_t>(first.raw_base()) % sector == 0);
    CHECK(first.payload_ptr() == first.raw_base() + first.head_pad());
    first.raw()[sector - 1] = std::byte{42};
    CHECK(first.payload()[0] == std::byte{42});
    first.payload()[1] = std::byte{13};
    CHECK(first.raw()[sector] == std::byte{13});

    auto second = DirectSlicePlanner::try_acquire(arena, 0, 8192, sector);
    CHECK(second && first.raw_base() != second.raw_base());
    CHECK(arena.available() == 0);
    expect_error(DirectSlicePlanner::try_acquire(arena, 0, 1), SliceError::exhausted);
    expect_error(DirectSlicePlanner::try_acquire(arena, 1, 8192, sector), SliceError::block_too_small);
    expect_error(DirectSlicePlanner::try_acquire(arena, 0, 1, 2048), SliceError::invalid_sector);
    expect_error(DirectSlicePlanner::try_acquire(arena, std::numeric_limits<std::uint64_t>::max(), 1),
                 SliceError::overflow);
    auto empty = DirectSlicePlanner::try_acquire(arena, 8193, 0, sector);
    CHECK(empty && empty.aligned_offset() == 8192 && empty.payload_available(0));
    CHECK(!empty.raw_base() && !empty.payload_ptr() && empty.raw_len() == 0);

    auto* address = first.raw_base();
    auto moved = std::move(first);
    expect_error(first, SliceError::inactive);
    CHECK(arena.available() == 0 && moved.raw_base() == address);
    second = std::move(moved);
    expect_error(moved, SliceError::inactive);
    CHECK(arena.available() == 1 && second.raw_base() == address);
    CHECK(second.payload()[0] == std::byte{42} && second.payload()[1] == std::byte{13});
    second.reset();
    second.reset();
    expect_error(second, SliceError::inactive);
    CHECK(arena.available() == 2);
    {
        auto view = DirectSlicePlanner::try_acquire(arena, 1, 8191, sector);
        CHECK(view && view.raw_len() == 8192 && arena.available() == 1);
    }
    CHECK(arena.available() == 2);
}

int main() {
    exercise(512);
    exercise(4096);

    AlignedSliceView survivor;
    {
        AlignedIoArena arena(4096, 1);
        survivor = DirectSlicePlanner::try_acquire(arena, 7, 100);
        CHECK(survivor);
        survivor.payload()[99] = std::byte{71};
    }
    CHECK(survivor.payload()[99] == std::byte{71});
}
