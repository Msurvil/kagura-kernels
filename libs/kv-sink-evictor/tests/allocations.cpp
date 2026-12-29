// SPDX-License-Identifier: MIT
// Count ordinary C++ allocations in the single-threaded test executable.
#include <cstddef>
#include <cstdlib>
#include <new>

namespace {
std::size_t calls = 0;
}

std::size_t allocation_count() noexcept { return calls; }

void* operator new(std::size_t n) {
    if (void* ptr = std::malloc(n == 0 ? 1 : n)) {
        ++calls;
        return ptr;
    }
    throw std::bad_alloc();
}

void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }
