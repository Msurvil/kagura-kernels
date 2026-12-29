#include "check.hpp"

#include <array>
#include <atomic>
#include <cstdlib>
#include <limits>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace test {
std::atomic<std::size_t> allocations{0};

void* allocate(std::size_t size, std::size_t alignment = 0) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    size = size ? size : 1;
    void* ptr = nullptr;
    if (!alignment) {
        ptr = std::malloc(size);
    } else {
#ifdef _WIN32
        ptr = _aligned_malloc(size, alignment);
#else
        if (size <= std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
            const auto padded = (size + alignment - 1) / alignment * alignment;
            ptr = std::aligned_alloc(alignment, padded);
        }
#endif
    }
    if (!ptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

void release_aligned(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}
} // namespace test

void* operator new(std::size_t size) { return test::allocate(size); }
void* operator new[](std::size_t size) { return test::allocate(size); }
void* operator new(std::size_t size, std::align_val_t alignment) {
    return test::allocate(size, static_cast<std::size_t>(alignment));
}
void* operator new[](std::size_t size, std::align_val_t alignment) {
    return test::allocate(size, static_cast<std::size_t>(alignment));
}
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::align_val_t) noexcept { test::release_aligned(ptr); }
void operator delete[](void* ptr, std::align_val_t) noexcept { test::release_aligned(ptr); }
void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept {
    test::release_aligned(ptr);
}
void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept {
    test::release_aligned(ptr);
}

int main() {
    namespace ws = warm_seeder;
    const auto start = test::allocations.load();
    ws::Histogram histogram(40, 128, 2048, ws::Weighting::exponential(64));
    const std::array<ws::ExpertId, 4> ids{127, 1, 2, 3}, invalid{1, 2, 3, 2};
    const std::array weights{0.5f, 0.25f, 0.125f, 0.125f};
    const auto baseline = test::allocations.load();
    CHECK(baseline > start);
    for (int pass = 0; pass < 2; ++pass) {
        histogram.clear();
        for (std::size_t pos = 0; pos < histogram.tokens(); ++pos) {
            for (std::size_t layer = 0; layer < histogram.layers(); ++layer) {
                CHECK(histogram.add(layer, {pos, ids, weights}));
            }
            CHECK(!histogram.add(0, {pos, invalid, weights}));
        }
    }
    CHECK(test::allocations.load() == baseline);
    CHECK(histogram.frequency(39)[127] == 2048);
    CHECK(histogram.utility(39)[1] > 0);
}
