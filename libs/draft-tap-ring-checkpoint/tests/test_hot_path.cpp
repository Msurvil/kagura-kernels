#include "test_support.hpp"

#include <atomic>
#include <new>

namespace {
std::atomic<bool> track_allocations{false};
std::atomic<std::size_t> allocation_count{0};
}

void* operator new(std::size_t size) {
    if (track_allocations.load(std::memory_order_relaxed)) allocation_count.fetch_add(1, std::memory_order_relaxed);
    if (void* result = std::malloc(size == 0 ? 1 : size)) return result;
    throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }

namespace tap_tests {
void test_hot_path() {
    draft_tap::TapRing ring(32, 4, 8);
    const auto value = tap_tests::frame(ring.frame_width(), 91);
    for (int i = 0; i < 32; ++i) ring.push(value);
    allocation_count.store(0, std::memory_order_relaxed);
    track_allocations.store(true, std::memory_order_relaxed);
    for (int i = 0; i < 10000; ++i) {
        ring.push(value);
        ring.rewind(1);
        ring.push(value);
    }
    track_allocations.store(false, std::memory_order_relaxed);
    tap_tests::require(allocation_count.load(std::memory_order_relaxed) == 0, "ring hot path allocated memory");
}
} // namespace tap_tests

int main() { return tap_tests::run(tap_tests::test_hot_path); }
