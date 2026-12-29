#include "check.hpp"

#include <limits>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace heap_test {

constinit std::atomic<std::uint64_t> calls{};

void* allocate(std::size_t bytes, std::size_t alignment = 0) {
    calls.fetch_add(1, std::memory_order_relaxed);
    if (bytes == 0) {
        bytes = 1;
    }
    void* memory = nullptr;
    if (alignment == 0) {
        memory = std::malloc(bytes);
    } else {
#ifdef _WIN32
        memory = _aligned_malloc(bytes, alignment);
#else
        if (bytes <= std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
            const auto rounded = (bytes + alignment - 1) & ~(alignment - 1);
            memory = std::aligned_alloc(alignment, rounded);
        }
#endif
    }
    if (!memory) {
        throw std::bad_alloc{};
    }
    return memory;
}

void free_aligned(void* memory) noexcept {
#ifdef _WIN32
    _aligned_free(memory);
#else
    std::free(memory);
#endif
}

} // namespace heap_test

void* operator new(std::size_t n) { return heap_test::allocate(n); }
void* operator new[](std::size_t n) { return heap_test::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    return heap_test::allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return heap_test::allocate(n, static_cast<std::size_t>(a));
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { heap_test::free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { heap_test::free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { heap_test::free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { heap_test::free_aligned(p); }

int main() {
    jitter_canary::JitterCanaryProbe probe({.window_size = 1024});
    const auto before = heap_test::calls.load();
    for (std::uint64_t i = 1; i <= 50'000; ++i) {
        test_support::feed(probe, i * 3911 % 7001);
        CHECK(probe.snapshot().sample_count == i);
    }
    CHECK(probe.reset());
    CHECK(heap_test::calls.load() == before);

    // Thread creation and teardown are outside the measured interval.
    CHECK(probe.start());
    while (probe.snapshot().sample_count < 2) {
        std::this_thread::yield();
    }
    const auto live_before = heap_test::calls.load();
    const auto until = probe.snapshot().sample_count + 20;
    while (probe.snapshot().sample_count < until) {
        std::this_thread::yield();
    }
    CHECK(heap_test::calls.load() == live_before);
    probe.stop();
}
