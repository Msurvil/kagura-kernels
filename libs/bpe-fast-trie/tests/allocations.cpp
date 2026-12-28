// SPDX-License-Identifier: MIT
#include <cstddef>
#include <cstdlib>
#include <new>

// All hot-path containers use the ordinary (unaligned) allocation functions.
// The test executable is single-threaded.
namespace {
std::size_t count = 0;
}

std::size_t allocation_count() noexcept { return count; }

void* operator new(std::size_t size) {
    if (auto* p = std::malloc(size == 0 ? 1 : size)) {
        ++count;
        return p;
    }
    throw std::bad_alloc{};
}

void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }
