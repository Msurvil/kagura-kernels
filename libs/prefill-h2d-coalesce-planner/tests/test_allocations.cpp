#include "support.hpp"

#include <cstring>
#include <limits>
#include <memory>
#include <new>

namespace test {

thread_local std::size_t allocations = 0;

// Store the allocation base just before an aligned result. The test can then
// intercept both ordinary and over-aligned new without platform-specific APIs.
void* allocate(std::size_t size, std::size_t alignment) {
    ++test::allocations;
    if (size == 0) {
        size = 1;
    }
    constexpr auto max_size = (std::numeric_limits<std::size_t>::max)();
    if (alignment > max_size - sizeof(void*) || size > max_size - alignment - sizeof(void*)) {
        throw std::bad_alloc{};
    }
    auto space = size + alignment;
    void* raw = std::malloc(space + sizeof(void*));
    if (raw == nullptr) {
        throw std::bad_alloc{};
    }
    void* ptr = static_cast<unsigned char*>(raw) + sizeof(void*);
    std::align(alignment, size, ptr, space);
    std::memcpy(static_cast<unsigned char*>(ptr) - sizeof(raw), &raw, sizeof(raw));
    return ptr;
}

void release(void* ptr) noexcept {
    if (ptr != nullptr) {
        void* raw;
        std::memcpy(&raw, static_cast<unsigned char*>(ptr) - sizeof(raw), sizeof(raw));
        std::free(raw);
    }
}

}  // namespace test

void* operator new(std::size_t size) { return test::allocate(size, alignof(std::max_align_t)); }
void* operator new[](std::size_t size) { return ::operator new(size); }
void* operator new(std::size_t size, std::align_val_t alignment) {
    return test::allocate(size, static_cast<std::size_t>(alignment));
}
void* operator new[](std::size_t size, std::align_val_t alignment) {
    return ::operator new(size, alignment);
}

void operator delete(void* ptr) noexcept { test::release(ptr); }
void operator delete[](void* ptr) noexcept { test::release(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { test::release(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { test::release(ptr); }
void operator delete(void* ptr, std::align_val_t) noexcept { test::release(ptr); }
void operator delete[](void* ptr, std::align_val_t) noexcept { test::release(ptr); }
void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept { test::release(ptr); }
void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept { test::release(ptr); }

int main() {
    namespace h2d = prefill_h2d;
    constexpr auto p = test::p;
    const auto initial = test::allocations;
    ::operator delete(::operator new(16));
    constexpr auto alignment = std::align_val_t{64};
    ::operator delete[](::operator new[](64, alignment), alignment);
    CHECK(test::allocations == initial + 2);

    std::array<h2d::ExpertSlot, 96> slots{};
    for (std::size_t i = 0; i < slots.size(); ++i) {
        slots[i] = {i, (slots.size() - 1 - i) * 4 * p + 1, 2 * p, i * 2 * p};
    }
    test::Buffers<96, 288> buffers;
    const auto before = test::allocations;
    for (unsigned i = 0; i < 128; ++i) {
        const h2d::PlanOptions options{p, (1 + i % 32) * p, h2d::DmaCostModel{6.0, 12.0}};
        const auto result = buffers.run(slots, options);
        CHECK(result && result.remap_count >= slots.size());
        const auto sizing = h2d::plan(test::arena, slots, options, buffers.work, {}, {});
        CHECK(sizing.status == h2d::Status::insufficient_output);
        CHECK(sizing.remap_count == result.remap_count && sizing.dma_count == result.dma_count);
    }
    CHECK(test::allocations == before);
}
