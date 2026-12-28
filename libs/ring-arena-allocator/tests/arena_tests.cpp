// SPDX-License-Identifier: MIT
#include <ring_arena.hpp>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <random>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {
using namespace ring_arena;

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #condition); \
    std::exit(EXIT_FAILURE); \
} } while (false)

static_assert(!std::is_copy_constructible_v<FrameArena>);
static_assert(!std::is_move_constructible_v<ScopedMark>);
static_assert(!std::is_move_constructible_v<RingScratch>);
static_assert(!std::is_copy_constructible_v<SlabPool>);

bool aligned(const std::byte* p, std::size_t alignment) {
    return p && reinterpret_cast<std::uintptr_t>(p) % alignment == 0;
}

void alignment() {
    alignas(4096) std::byte backing[8192]{};
    for (std::size_t a = 1; a <= 4096; a *= 2) {
        FrameArena owned(sizeof backing);
        FrameArena borrowed(backing + 1, sizeof backing - 1);
        CHECK(aligned(owned.allocate(1, 1), 4096));
        CHECK(aligned(owned.allocate(17, a), a));
        CHECK(aligned(borrowed.allocate(17, a), a));
        CHECK(borrowed.used_bytes() == a - 1 + 17);

        RingScratch ring(backing + 1, sizeof backing - 1);
        const auto h = ring.acquire(17, a);
        CHECK(h && aligned(h.data(), a) && h.size() == 17);
        CHECK(ring.used_bytes() == a - 1 + 17);
        CHECK(ring.release(h));

        for (bool guards : {false, true}) {
            SlabPool pool(19, 3, a, guards);
            for (int i = 0; i < 3; ++i) {
                const auto block = pool.allocate();
                CHECK(block && aligned(pool.get(block), a));
                std::memset(pool.get(block), i, 19);
            }
            CHECK(pool.verify_integrity());
        }
    }
}

void marks() {
    FrameArena arena(256);
    CHECK(arena.allocate(7, 1));
    {
        ScopedMark outer(arena);
        auto* a = arena.allocate(10, 32);
        CHECK(a && arena.used_bytes() == 42);
        {
            auto inner = arena.scoped_mark();
            CHECK(arena.allocate(9, 64));
            CHECK(arena.used_bytes() == 73);
        }
        CHECK(arena.used_bytes() == 42);
        CHECK(arena.allocate(1, 1) == a + 10);
    }
    CHECK(arena.used_bytes() == 7 && arena.remaining_bytes() == 249);
    CHECK(arena.peak_bytes() == 73);
    {
        ScopedMark old(arena);
        arena.reset();
        CHECK(arena.allocate(3, 1));
    }
    CHECK(arena.used_bytes() == 3);
    arena.reset();
    CHECK(arena.used_bytes() == 0 && arena.peak_bytes() == 73);
}

void ring() {
    RingScratch fifo(100);
    RingScratch other(100);
    const auto a = fifo.acquire(20, 1);
    const auto b = fifo.acquire(70, 1);
    CHECK(a && b && b.data() == a.data() + 20);
    std::memset(b.data(), 77, b.size());
    CHECK(!fifo.release({}) && !other.release(a) && !fifo.release(b));
    CHECK(!fifo.acquire(11, 1));
    CHECK(fifo.release(a) && !fifo.release(a));
    CHECK(fifo.remaining_bytes() == 30);
    CHECK(!fifo.acquire(21, 1)); // Split free space, neither span fits.
    CHECK(fifo.used_bytes() == 70 && fifo.peak_bytes() == 90);
    // Aligning at 90 would skip 38 bytes. Wrapping costs only 10.
    const auto c = fifo.acquire(20, 64);
    CHECK(c && c.data() == a.data());
    std::memset(c.data(), 22, c.size());
    CHECK(fifo.used_bytes() == 100 && !fifo.acquire(1, 1));
    CHECK(!fifo.release(c) && !fifo.release(a));
    for (std::size_t i = 0; i < b.size(); ++i) {
        CHECK(b.data()[i] == std::byte{77});
    }
    CHECK(fifo.release(b) && fifo.used_bytes() == 20);
    const auto d = fifo.acquire(80, 1); // The old wrap gap is immediately usable.
    CHECK(d && d.data() == c.data() + 20);
    CHECK(fifo.release(c) && !fifo.release(c));
    CHECK(fifo.release(d));
    CHECK(fifo.remaining_bytes() == 100 && fifo.peak_bytes() == 100);
    const auto full = fifo.acquire(100, 1);
    CHECK(full && full.data() == a.data() && !fifo.release(a));
    CHECK(fifo.release(full));

    alignas(64) std::byte buffer[65]{};
    RingScratch unaligned(buffer + 1, 64);
    const auto x = unaligned.acquire(24, 1);
    const auto y = unaligned.acquire(39, 1);
    CHECK(x && y && unaligned.release(x));
    CHECK(!unaligned.acquire(10, 16)); // One skipped byte plus 15 bytes of padding.
    const auto z = unaligned.acquire(9, 16);
    CHECK(z && z.data() == buffer + 16 && unaligned.remaining_bytes() == 0);
    CHECK(unaligned.release(y) && unaligned.release(z));
}

void slab() {
    SlabPool pool(1, 2, 1);
    CHECK(pool.redzones_enabled() == default_redzones);
    SlabPool other(1, 2, 1);
    const auto a = pool.allocate();
    const auto b = pool.allocate();
    const auto foreign = other.allocate();
    CHECK(a && b && foreign && a.index() != b.index());
    CHECK(!pool.allocate() && pool.used_bytes() == 2 && pool.remaining_bytes() == 0);
    CHECK(!pool.get({}) && !pool.deallocate({}) && !pool.get(foreign));
    CHECK(!pool.deallocate(foreign) && !other.deallocate(a));
    auto* first = pool.get(a);
    CHECK(first && first != pool.get(b));
    CHECK(pool.deallocate(a));
    CHECK(!pool.get(a) && !pool.deallocate(a));
    const auto reused = pool.allocate();
    CHECK(reused.index() == a.index() && reused.generation() != a.generation());
    const SlabPool& view = pool;
    CHECK(view.get(reused) == first && !view.get(a) && !pool.deallocate(a));
    CHECK(pool.verify_integrity() && pool.used_bytes() == 2);
    CHECK(pool.deallocate(b) && pool.deallocate(reused));
    CHECK(pool.used_bytes() == 0 && pool.peak_bytes() == 2 && pool.verify_integrity());
}

void redzones() {
    SlabPool pool(37, 4, 32, true);
    CHECK(pool.redzones_enabled() && pool.verify_integrity());
    const auto h = pool.allocate();
    auto* p = pool.get(h);
    CHECK(p);
    std::memset(p, 0, pool.block_size());
    CHECK(pool.verify_integrity());
    // Deliberately flip guard bytes inside the backing allocation.
    for (auto* guard : {p - 1, p + 37}) {
        *guard ^= std::byte{1};
        CHECK(!pool.verify_integrity() && !pool.deallocate(h));
        CHECK(pool.used_bytes() == 37 && pool.get(h) == p);
        *guard ^= std::byte{1};
        CHECK(pool.verify_integrity());
    }
    CHECK(pool.deallocate(h));
    p[37] ^= std::byte{1};
    CHECK(!pool.verify_integrity() && !pool.allocate() && pool.used_bytes() == 0);
    p[37] ^= std::byte{1};
    CHECK(pool.verify_integrity() && pool.allocate());
    SlabPool plain(37, 4, 32, false);
    CHECK(!plain.redzones_enabled() && plain.verify_integrity());
}

void boundaries() {
    constexpr auto huge = (std::numeric_limits<std::size_t>::max)();
    FrameArena frame(64);
    RingScratch fifo(64);
    for (std::size_t a : std::array<std::size_t, 5>{0, 3, 4095, 8192, huge}) {
        CHECK(!frame.allocate(1, a) && !fifo.acquire(1, a));
        CHECK(!SlabPool(1, 1, a).allocate());
    }
    for (std::size_t n : std::array<std::size_t, 5>{0, 65, huge / 2, huge - 15, huge}) {
        CHECK(!frame.allocate(n, 4096) && !fifo.acquire(n, 4096));
    }
    CHECK(frame.peak_bytes() == 0 && fifo.peak_bytes() == 0);
    CHECK(frame.allocate(1, 1) && !frame.allocate(1, 64));
    CHECK(!frame.allocate(huge, 32) && frame.used_bytes() == 1);
    CHECK(frame.allocate(63, 1) && !frame.allocate(1, 1));
    CHECK(frame.remaining_bytes() == 0 && frame.peak_bytes() == 64);
    const auto first = fifo.acquire(1, 1);
    CHECK(first && !fifo.acquire(1, 64) && fifo.used_bytes() == 1);
    const auto rest = fifo.acquire(63, 1);
    CHECK(rest && !fifo.acquire(1, 1));
    CHECK(fifo.release(first) && fifo.release(rest));

    CHECK(!FrameArena(nullptr, 64).allocate(1) && !RingScratch(nullptr, 64).acquire(1));
    CHECK(!FrameArena(0).allocate(1) && !RingScratch(0).acquire(1));
    CHECK(!FrameArena(huge).allocate(1) && !RingScratch(huge).acquire(1));
    CHECK(!SlabPool(0, 1).allocate() && !SlabPool(1, 0).allocate());
    CHECK(!SlabPool(huge, 1, 4096, true).allocate());
    CHECK(!SlabPool(huge / 2, 1, 4096, true).allocate());
    CHECK(!SlabPool(16, huge / 16 + 1, 32).allocate());
    CHECK(!SlabPool(1, huge, 1).verify_integrity());
}

constexpr int operations = 50'000;

void differential() {
    std::mt19937 rng(0x5157u);
    constexpr std::size_t capacity = 1021;
    // Both borrowed spans start seven bytes past a page boundary.
    alignas(4096) std::byte bytes[capacity + 7]{};
    alignas(4096) std::byte frame_bytes[capacity + 7]{};
    const auto round_offset = [](std::size_t n, std::size_t a) {
        return ((n + 7 + a - 1) / a) * a - 7;
    };
    FrameArena frame(frame_bytes + 7, capacity);
    std::size_t bump = 0, frame_peak = 0;

    // The reference queue uses unbounded logical positions and absolute start
    // offsets instead of physical cursors or reservation sizes.
    RingScratch fifo(bytes + 7, capacity);
    struct Record {
        RingScratch::Handle handle;
        std::size_t begin;
        std::byte fill;
    };
    std::deque<Record> queue;
    std::size_t read = 0, write = 0, ring_peak = 0;
    const auto pop = [&] {
        const auto r = queue.front();
        queue.pop_front();
        for (std::size_t i = 0; i < r.handle.size(); ++i) {
            CHECK(r.handle.data()[i] == r.fill);
        }
        CHECK(fifo.release(r.handle) && !fifo.release(r.handle));
        if (queue.empty()) {
            read = write = 0;
        } else {
            read = queue.front().begin;
        }
    };

    constexpr std::size_t count = 29;
    SlabPool pool(23, count, 32, true);
    std::vector<SlabPool::Handle> live;
    std::array<SlabPool::Handle, count> stale{};
    std::size_t pool_peak = 0;
    for (int step = 0; step < operations; ++step) {
        const std::size_t n = 1 + rng() % 160;
        const std::size_t a = std::size_t{1} << (rng() % 9);
        if (rng() % 13 == 0) {
            bump = 0;
            frame.reset();
        } else {
            const auto start = round_offset(bump, a);
            auto* const p = frame.allocate(n, a);
            if (start + n <= capacity) {
                CHECK(p == frame_bytes + 7 + start);
                bump = start + n;
                frame_peak = std::max(frame_peak, bump);
            } else {
                CHECK(!p);
            }
        }
        CHECK(frame.used_bytes() == bump && frame.peak_bytes() == frame_peak);

        if (!queue.empty() && rng() % 5 < 2) {
            pop();
        } else {
            const auto lap = write / capacity * capacity;
            auto begin = write;
            auto start = lap + round_offset(write % capacity, a);
            if (start + n > lap + capacity) {
                begin = lap + capacity;
                start = begin + round_offset(0, a);
            }
            const auto h = fifo.acquire(n, a);
            if (start + n <= read + capacity) {
                CHECK(h && h.size() == n && h.data() == bytes + 7 + start % capacity);
                const auto fill = static_cast<unsigned char>(rng() % 256);
                std::memset(h.data(), fill, n);
                write = start + n;
                queue.push_back({h, begin, std::byte{fill}});
                ring_peak = std::max(ring_peak, write - read);
            } else {
                CHECK(!h);
            }
        }
        CHECK(fifo.used_bytes() == write - read && fifo.peak_bytes() == ring_peak);
        CHECK(fifo.remaining_bytes() == capacity - (write - read));

        if (!live.empty() && rng() % 10 < 5) {
            const auto k = rng() % live.size();
            const auto h = live[k];
            CHECK(pool.get(h) && pool.deallocate(h));
            stale[h.index()] = h;
            CHECK(!pool.get(h) && !pool.deallocate(h));
            live[k] = live.back();
            live.pop_back();
        } else {
            const auto h = pool.allocate();
            CHECK(static_cast<bool>(h) == (live.size() < count));
            if (h) {
                CHECK(h.index() < count && aligned(pool.get(h), 32));
                CHECK(!pool.get(stale[h.index()]) && !pool.deallocate(stale[h.index()]));
                for (auto existing : live) {
                    CHECK(existing.index() != h.index() && pool.get(existing) != pool.get(h));
                }
                live.push_back(h);
                pool_peak = std::max(pool_peak, live.size());
            }
        }
        CHECK(pool.verify_integrity() && pool.used_bytes() == live.size() * 23);
        CHECK(pool.peak_bytes() == pool_peak * 23);
    }
    while (!queue.empty()) {
        pop();
    }
    for (auto h : live) {
        CHECK(pool.deallocate(h));
    }
    CHECK(!fifo.used_bytes() && !pool.used_bytes() && pool.verify_integrity());
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        return EXIT_FAILURE;
    }
    const std::string_view suite(argv[1]);
    if (suite == "alignment") alignment();
    else if (suite == "marks") marks();
    else if (suite == "ring") ring();
    else if (suite == "slab") slab();
    else if (suite == "redzones") redzones();
    else if (suite == "boundaries") boundaries();
    else if (suite == "differential") differential();
    else return EXIT_FAILURE;
}
