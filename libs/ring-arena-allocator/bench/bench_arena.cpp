// SPDX-License-Identifier: MIT
#include <ring_arena.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {
using namespace ring_arena;
using Clock = std::chrono::steady_clock;
constexpr std::size_t batch = 32;

[[noreturn]] void failed() {
    std::fputs("Unexpected allocation or release failure\n", stderr);
    std::exit(EXIT_FAILURE);
}

// Force the same observable payload access for all four allocators.
inline void touch(volatile std::byte* p) {
    if (!p) failed();
    *p = std::byte{1};
}

template<class Function>
double measure(Function run_batch) {
    const auto elapsed = [&](std::size_t repetitions) {
        const auto start = Clock::now();
        for (std::size_t i = 0; i < repetitions; ++i) {
            run_batch();
        }
        return std::chrono::duration<double, std::nano>(Clock::now() - start).count();
    };
    // Warm the storage and calibrate separately for each size and allocator.
    std::size_t repetitions = 128;
    while (elapsed(repetitions) < 5'000'000.0 && repetitions < (1u << 22)) {
        repetitions *= 2;
    }
    std::array<double, 7> samples{};
    for (auto& sample : samples) {
        sample = elapsed(repetitions) / static_cast<double>(repetitions * batch);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void benchmark(std::size_t size) {
    FrameArena frame(batch * size);
    RingScratch ring(batch * size);
    SlabPool slab(size, batch, default_alignment, false);

    const auto bump = measure([&] {
        for (std::size_t i = 0; i < batch; ++i) {
            touch(frame.allocate(size));
        }
        frame.reset();
    });
    const auto fifo = measure([&] {
        std::array<RingScratch::Handle, batch> handles;
        for (auto& h : handles) {
            h = ring.acquire(size);
            touch(h.data());
        }
        for (const auto& h : handles) {
            if (!ring.release(h)) failed();
        }
    });
    const auto pool = measure([&] {
        std::array<SlabPool::Handle, batch> handles;
        for (auto& h : handles) {
            h = slab.allocate();
            touch(slab.get(h));
        }
        for (const auto& h : handles) {
            if (!slab.deallocate(h)) failed();
        }
    });
    const auto heap = measure([&] {
        std::array<void*, batch> pointers;
        for (auto& p : pointers) {
            p = std::malloc(size);
            touch(static_cast<std::byte*>(p));
        }
        for (auto* p : pointers) {
            std::free(p);
        }
    });
    std::printf("%7zu %12.2f %12.2f %12.2f %12.2f\n", size, bump, fifo, pool, heap);
}
} // namespace

int main() {
    std::puts("Median ns/op including release or amortized reset (32 live blocks)");
    std::puts("  bytes   FrameArena  RingScratch     SlabPool  malloc/free");
    for (std::size_t size = 64; size <= 65536; size *= 2) {
        benchmark(size);
    }
}
