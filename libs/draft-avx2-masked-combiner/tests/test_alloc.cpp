#include "test_common.hpp"

#include <array>
#include <atomic>
#include <cstdlib>
#include <new>

namespace {
std::atomic<std::size_t> allocations{0};
}

void* operator new(std::size_t size) {
    if (void* pointer = std::malloc(size)) {
        allocations.fetch_add(1, std::memory_order_relaxed);
        return pointer;
    }
    throw std::bad_alloc();
}
void* operator new[](std::size_t size) {
    if (void* pointer = std::malloc(size)) {
        allocations.fetch_add(1, std::memory_order_relaxed);
        return pointer;
    }
    throw std::bad_alloc();
}
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }

void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
    void* pointer = std::malloc(size);
    if (pointer != nullptr) allocations.fetch_add(1, std::memory_order_relaxed);
    return pointer;
}
void* operator new[](std::size_t size, const std::nothrow_t&) noexcept {
    void* pointer = std::malloc(size);
    if (pointer != nullptr) allocations.fetch_add(1, std::memory_order_relaxed);
    return pointer;
}
void operator delete(void* pointer, const std::nothrow_t&) noexcept { std::free(pointer); }
void operator delete[](void* pointer, const std::nothrow_t&) noexcept { std::free(pointer); }

int main() {
    constexpr std::size_t dimension = 64;
    std::array<float, dimension> base{};
    std::array<float, dimension> row{};
    std::array<float, dimension> output{};
    const std::array<masked_combiner::slot_id_t, 1> slots{1};
    const std::array<float, 1> weights{0.5f};
    const std::array<const float*, 1> rows{row.data()};
    allocations.store(0, std::memory_order_relaxed);
    masked_combiner::combine_fp32(base.data(), slots.data(), weights.data(), rows.data(), 1,
                                   dimension, output.data());
    test_support::require(allocations.load(std::memory_order_relaxed) == 0,
                          "hot path allocated heap memory");
    return 0;
}
