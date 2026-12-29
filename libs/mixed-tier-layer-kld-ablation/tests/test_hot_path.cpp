#include "mixed_tier/ablation.hpp"

#include <atomic>
#include <cstdlib>
#include <new>

namespace {
std::atomic<bool> tracking{false};
std::atomic<std::size_t> allocations{0};
}

void* operator new(std::size_t size) {
    if (tracking.load(std::memory_order_relaxed)) {
        allocations.fetch_add(1, std::memory_order_relaxed);
    }
    if (void* pointer = std::malloc(size == 0U ? 1U : size)) {
        return pointer;
    }
    throw std::bad_alloc{};
}

void* operator new[](std::size_t size) {
    return ::operator new(size);
}

void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }

int main() {
    using namespace mixed_tier_layer_kld;
    tracking.store(true, std::memory_order_relaxed);
    const auto high = precision_name(Precision::High);
    const auto ultra = precision_name(Precision::Ultra);
    tracking.store(false, std::memory_order_relaxed);
    if (allocations.load(std::memory_order_relaxed) != 0U || high != "High" || ultra != "Ultra") {
        return 1;
    }
    return 0;
}
