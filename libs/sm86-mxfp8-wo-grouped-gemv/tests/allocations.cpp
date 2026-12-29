// SPDX-License-Identifier: MIT
#include "data.hpp"

#include <cstdlib>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;

void* counted(void* ptr) {
    if (!ptr) {
        throw std::bad_alloc();
    }
    ++allocations;
    return ptr;
}

void release_aligned(void* p) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace

void* operator new(std::size_t size) {
    return counted(std::malloc(size ? size : 1));
}

void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

void* operator new(std::size_t size, std::align_val_t alignment) {
    const auto a = static_cast<std::size_t>(alignment);
#ifdef _MSC_VER
    return counted(_aligned_malloc(size ? size : 1, a));
#else
    if (size > SIZE_MAX - a) {
        throw std::bad_alloc();
    }
    return counted(std::aligned_alloc(a, size ? ((size + a - 1) / a) * a : a));
#endif
}

void* operator new[](std::size_t size, std::align_val_t a) { return ::operator new(size, a); }
void operator delete(void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }

int main() {
    test::Data d({8, 17, 544, 512});
    d.randomize();
    const auto before = allocations;
    for (int m = 1; m <= 8; ++m) {
        auto p = d.view();
        p.shape.m = m;
        if (!mxfp8::fused_cpu(p) ||
            !mxfp8::unfused_cpu(p, d.scratch.data(), d.scratch.size())) {
            return 1;
        }
    }
    return before != 0 && allocations == before ? 0 : 1;
}
