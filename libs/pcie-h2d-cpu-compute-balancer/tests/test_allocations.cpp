#include "check.hpp"

#include <pcie_moe/simulation.hpp>

#include <cstdlib>
#include <limits>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {

std::size_t allocations = 0;

void* counted_allocate(std::size_t size) {
    ++allocations;
    if (void* ptr = std::malloc(size == 0 ? 1 : size)) {
        return ptr;
    }
    throw std::bad_alloc();
}

void* counted_aligned(std::size_t size, std::align_val_t alignment) {
    ++allocations;
    const auto multiple = static_cast<std::size_t>(alignment);
    if (size == 0) {
        size = 1;
    }
#ifdef _WIN32
    void* ptr = _aligned_malloc(size, multiple);
#else
    if (size > std::numeric_limits<std::size_t>::max() - (multiple - 1)) {
        throw std::bad_alloc();
    }
    const auto rounded = ((size + multiple - 1) / multiple) * multiple;
    void* ptr = std::aligned_alloc(multiple, rounded);
#endif
    if (ptr == nullptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

void free_aligned(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

} // namespace

void* operator new(std::size_t size) { return ::counted_allocate(size); }
void* operator new[](std::size_t size) { return ::counted_allocate(size); }
void* operator new(std::size_t size, std::align_val_t a) { return ::counted_aligned(size, a); }
void* operator new[](std::size_t size, std::align_val_t a) { return ::counted_aligned(size, a); }
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::align_val_t) noexcept { ::free_aligned(ptr); }
void operator delete[](void* ptr, std::align_val_t) noexcept { ::free_aligned(ptr); }
void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept { ::free_aligned(ptr); }
void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept { ::free_aligned(ptr); }

int main() {
    namespace sim = pcie_moe::sim;
    const auto before = allocations;
    pcie_moe::SplitBalancer controller;
    for (std::size_t epoch = 0; epoch < 16; ++epoch) {
        for (std::size_t round = 0; round < sim::rounds; ++round) {
            for (std::size_t i = 0; i < pcie_moe::layer_count; ++i) {
                const auto layer = sim::fixture(sim::Scenario::combined, round, i);
                const auto a = controller.decide(i, layer.work);
                const auto t = sim::execute(layer, a.alpha_pi);
                const auto seed = static_cast<std::uint32_t>(round + i + epoch);
                CHECK(controller.observe(i, layer.work, a.alpha_pi, sim::noisy(t, seed)));
            }
        }
    }
    CHECK(allocations == before);
}
