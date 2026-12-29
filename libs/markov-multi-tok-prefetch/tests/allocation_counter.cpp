// SPDX-License-Identifier: MIT
#include <atomic>
#include <cstdlib>
#include <new>

namespace {
std::atomic<std::size_t> calls{};
}

std::size_t allocation_count() noexcept {
    return calls.load(std::memory_order_relaxed);
}

void* operator new(std::size_t size) {
    calls.fetch_add(1, std::memory_order_relaxed);
    if (void* memory = std::malloc(size ? size : 1)) return memory;
    throw std::bad_alloc();
}

void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* memory) noexcept { std::free(memory); }
void operator delete[](void* memory) noexcept { std::free(memory); }
void operator delete(void* memory, std::size_t) noexcept { std::free(memory); }
void operator delete[](void* memory, std::size_t) noexcept { std::free(memory); }
