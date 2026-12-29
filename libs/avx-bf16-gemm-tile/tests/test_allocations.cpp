// SPDX-License-Identifier: MIT
#include "avx_bf16_gemm.hpp"

#include <cstdio>
#include <cstdlib>
#include <new>
#include <vector>
#if defined(_MSC_VER)
#include <malloc.h>
#endif

namespace {
using std::size_t;
size_t allocations = 0;
}

void* operator new(size_t bytes) {
    ++allocations;
    if (void* p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](size_t bytes) { return ::operator new(bytes); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, size_t) noexcept { ::operator delete(p); }

void* operator new(size_t bytes, std::align_val_t alignment) {
    ++allocations;
    const size_t a = static_cast<size_t>(alignment);
#if defined(_MSC_VER)
    void* p = _aligned_malloc(bytes ? bytes : 1, a);
#else
    const size_t size = bytes ? bytes : 1;
    void* p = std::aligned_alloc(a, ((size - 1) / a + 1) * a);
#endif
    if (p) return p;
    throw std::bad_alloc();
}
void* operator new[](size_t bytes, std::align_val_t a) { return ::operator new(bytes, a); }
void operator delete(void* p, std::align_val_t) noexcept {
#if defined(_MSC_VER)
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    using namespace avx_bf16;
    constexpr size_t m = 13, n = 33, k = 301;
    std::vector<std::uint16_t> a(m * k, 0x3f80), b(n * k, 0x3f80);
    std::vector<float> c(m * n);
    std::vector<std::byte> scratch(gemm_bf16_scratch_bytes());
    const size_t before = allocations;
    for (Backend backend : {Backend::Auto, Backend::Scalar, Backend::AVX2}) {
        if (backend == Backend::AVX2 && !avx2_available()) continue;
        for (float beta : {0.0f, 1.0f}) {
            if (gemm_bf16(m, n, k, 1, a.data(), k, b.data(), k, beta, c.data(), n,
                          scratch.data(), scratch.size(), false, true, backend) != Status::Success)
                return 1;
            if (c.back() != (1 + beta) * k) return 1;
        }
    }
    if (allocations != before) {
        std::fprintf(stderr, "%zu allocations during GEMM\n", allocations - before);
        return 1;
    }
    return 0;
}
