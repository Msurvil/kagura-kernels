#include "check.hpp"
#include "direct_io/direct_slice_planner.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cstdint>
#include <thread>

using namespace direct_io;

int main() {
    constexpr std::size_t block_size = 16384;
    constexpr std::size_t blocks = 3;
    constexpr std::size_t workers = 8;
    constexpr std::size_t iterations = 25000;
    AlignedIoArena arena(block_size, blocks);
    std::array<IoLease, blocks> held;
    std::uintptr_t base = UINTPTR_MAX;
    for (auto& lease : held) {
        lease = arena.try_acquire();
        CHECK(lease);
        base = std::min(base, reinterpret_cast<std::uintptr_t>(lease.data()));
    }

    std::array<std::atomic<bool>, blocks> occupied{};
    std::barrier gate(workers + 1);
    std::array<std::thread, workers> threads;
    for (std::size_t id = 0; id < workers; ++id) {
        threads[id] = std::thread([&, id] {
            CHECK(!arena.try_acquire());
            CHECK(DirectSlicePlanner::try_acquire(arena, 3, 1).error() == SliceError::exhausted);
            gate.arrive_and_wait();
            gate.arrive_and_wait();
            for (std::size_t i = 0; i < iterations; ++i) {
                const auto sector = (id + i) % 2 == 0 ? 512u : 4096u;
                const auto offset = i * 137 + id * 37;
                auto view = DirectSlicePlanner::try_acquire(arena, offset, 8193, sector);
                while (!view) {
                    CHECK(view.error() == SliceError::exhausted);
                    std::this_thread::yield();
                    view = DirectSlicePlanner::try_acquire(arena, offset, 8193, sector);
                }
                const auto address = reinterpret_cast<std::uintptr_t>(view.raw_base());
                CHECK(address >= base && (address - base) % block_size == 0);
                const auto index = (address - base) / block_size;
                CHECK(index < blocks && !occupied[index].exchange(true));
                const auto marker = static_cast<std::byte>(id + 1);
                view.raw().front() = marker;
                view.payload().back() = marker;
                if (i % 127 == 0) {
                    std::this_thread::yield();
                    CHECK(arena.available() < blocks);
                }
                CHECK(view.raw().front() == marker && view.payload().back() == marker);
                CHECK(occupied[index].exchange(false));
            }
        });
    }
    gate.arrive_and_wait();
    for (auto& lease : held) {
        lease.reset();
    }
    gate.arrive_and_wait();
    for (auto& worker : threads) {
        worker.join();
    }
    CHECK(arena.available() == blocks);
    for (auto& lease : held) {
        lease = arena.try_acquire();
        CHECK(lease);
        const auto index = (reinterpret_cast<std::uintptr_t>(lease.data()) - base) / block_size;
        CHECK(index < blocks && !occupied[index].exchange(true));
    }
    CHECK(!arena.try_acquire());
}
