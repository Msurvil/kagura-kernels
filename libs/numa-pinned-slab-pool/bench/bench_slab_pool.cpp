// SPDX-License-Identifier: MIT
#include <numa/slab_pool.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {

constexpr std::size_t alignment = 4096;
constexpr std::size_t samples = 7;
constexpr std::size_t iterations = 20000;
constexpr std::size_t warmup = 128;
using Timings = std::array<double, samples>;

// Make both pointers observable without adding a payload access or page fault.
void* volatile observed;

[[noreturn]] void fail() {
    std::fputs("Allocation failed or unexpected pool miss\n", stderr);
    std::exit(EXIT_FAILURE);
}

void allocate_and_free(std::size_t bytes) {
#ifdef _WIN32
    void* ptr = _aligned_malloc(bytes, alignment);
#else
    void* ptr = std::aligned_alloc(alignment, bytes);
#endif
    if (!ptr) {
        fail();
    }
    observed = ptr;
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

template<class Operation>
double time_batch(Operation operation) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    for (std::size_t i = 0; i < iterations; ++i) {
        operation();
    }
    const auto elapsed = Clock::now() - start;
    return std::chrono::duration<double, std::nano>(elapsed).count() / iterations;
}

double median(Timings values) {
    std::sort(values.begin(), values.end());
    return values[samples / 2];
}

void measure(std::size_t bytes) {
    numa::PinnedSlabPool pool(bytes, 0, alignment);
    auto recycle = [&] {
        auto slab = pool.acquire_slab(bytes, false);
        if (!slab) {
            fail();
        }
        observed = slab.data();
        pool.release_slab(slab);
    };
    auto direct = [bytes] { allocate_and_free(bytes); };

    for (std::size_t i = 0; i < warmup; ++i) {
        recycle();
        direct();
    }
    Timings cached{};
    Timings baseline{};
    for (std::size_t i = 0; i < samples; ++i) {
        if (i % 2 == 0) {
            cached[i] = time_batch(recycle);
            baseline[i] = time_batch(direct);
        } else {
            baseline[i] = time_batch(direct);
            cached[i] = time_batch(recycle);
        }
    }
    const auto stats = pool.stats();
    if (stats.recycle_hits != warmup + samples * iterations - 1 || stats.active_slabs != 0) {
        fail();
    }
    std::printf("%8zu %16.1f %16.1f\n", bytes / 1024, median(cached), median(baseline));
}

} // namespace

int main() {
    std::printf("Median ns/op, %zu batches x %zu pairs, %zu-byte alignment, unpinned\n",
                samples, iterations, alignment);
#ifdef _WIN32
    std::puts("     KiB         pool hit  _aligned_malloc");
#else
    std::puts("     KiB         pool hit    aligned_alloc");
#endif
    for (std::size_t bytes = 64 * 1024; bytes <= 4 * 1024 * 1024; bytes *= 2) {
        measure(bytes);
    }
}
