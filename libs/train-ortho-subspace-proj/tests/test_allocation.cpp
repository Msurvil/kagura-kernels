#include "train_ortho/ortho_subspace.hpp"

#include <atomic>
#include <cassert>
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
    if (void* pointer = std::malloc(size == 0 ? 1 : size)) {
        return pointer;
    }
    throw std::bad_alloc();
}

void* operator new[](std::size_t size) {
    if (tracking.load(std::memory_order_relaxed)) {
        allocations.fetch_add(1, std::memory_order_relaxed);
    }
    if (void* pointer = std::malloc(size == 0 ? 1 : size)) {
        return pointer;
    }
    throw std::bad_alloc();
}

void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }

int main() {
    train_ortho::Matrix weights(16, 64);
    train_ortho::Matrix basis(64, 4, 0.0);
    for (std::size_t component = 0; component < basis.cols(); ++component) {
        basis(component, component) = 1.0;
    }
    for (std::size_t i = 0; i < weights.size(); ++i) {
        weights.data()[i] = static_cast<double>(i) * 0.01;
    }
    train_ortho::Matrix copy = weights;
    tracking.store(true, std::memory_order_relaxed);
    allocations.store(0, std::memory_order_relaxed);
    train_ortho::project_columns_inplace(copy, basis);
    tracking.store(false, std::memory_order_relaxed);
    assert(allocations.load(std::memory_order_relaxed) == 0);
    return 0;
}
