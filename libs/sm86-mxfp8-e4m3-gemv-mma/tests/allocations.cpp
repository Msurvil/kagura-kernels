// SPDX-License-Identifier: MIT
#include "mxfp8/mxfp8.hpp"

#include <array>
#include <atomic>
#include <cstdlib>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::atomic<unsigned> calls{0};

void* allocate(std::size_t size, std::size_t align = 0) {
    ++calls;
    if (!size) size = 1;
    void* p;
    if (align == 0) {
        p = std::malloc(size);
    } else {
#ifdef _MSC_VER
        p = _aligned_malloc(size, align);
#else
        p = std::aligned_alloc(align, (size + align - 1) / align * align);
#endif
    }
    if (!p) throw std::bad_alloc{};
    return p;
}

void free_aligned(void* p) {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}
}  // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

int main() {
    using namespace mxfp8;
    std::array<float, 32> x{}, f{};
    std::array<BFloat16, 32> b{};
    x.fill(2.0f);
    const auto before = calls.load();
    float y = 0;
    for (int i = 0; i < 100; ++i) {
        const auto w = quantize(x);
        dequantize(w, f);
        dequantize_bf16(w, b);
        if (!reference_gemm(f.data(), &w, &y, 1, 1, 32) || y != 128) return 1;
        if (!reference_gemm(b.data(), &w, &y, 1, 1, 32) || y != 128) return 1;
    }
    return calls.load() == before ? 0 : 1;
}
