#include "graph_quant_observer/observer.hpp"

#include <array>
#include <atomic>
#include <cassert>
#include <cstdlib>
#include <new>

namespace {
std::atomic<std::size_t> allocation_count{0};
}

void* operator new(std::size_t size) {
    allocation_count.fetch_add(1, std::memory_order_relaxed);
    if (void* pointer = std::malloc(size)) {
        return pointer;
    }
    throw std::bad_alloc();
}

void* operator new[](std::size_t size) {
    allocation_count.fetch_add(1, std::memory_order_relaxed);
    if (void* pointer = std::malloc(size)) {
        return pointer;
    }
    throw std::bad_alloc();
}

void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }

int main() {
    using namespace graph_quant_observer;
    ObserverConfig config;
    config.kind = ObserverKind::Percentile;
    config.reservoir_capacity = 128;
    auto observer = make_observer(config);
    const std::array<float, 16> values{
        -2.0F, -1.75F, -1.5F, -1.25F, -1.0F, -0.75F, -0.5F, -0.25F,
        0.0F, 0.25F, 0.5F, 0.75F, 1.0F, 1.25F, 1.5F, 1.75F};
    allocation_count.store(0, std::memory_order_relaxed);
    for (int iteration = 0; iteration < 200; ++iteration) {
        observer->observe(values);
    }
    assert(allocation_count.load(std::memory_order_relaxed) == 0);
    return 0;
}
