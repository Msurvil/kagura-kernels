// SPDX-License-Identifier: MIT
#include "kv_int4.hpp"

#include <cstdlib>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;
}

void* operator new(std::size_t size) {
    ++allocations;
    if (auto* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}

void* operator new(std::size_t size, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
#ifdef _WIN32
    auto* p = _aligned_malloc(size ? size : 1, a);
#else
    auto* p = std::aligned_alloc(a, size ? ((size + a - 1) / a) * a : a);
#endif
    if (!p) throw std::bad_alloc();
    return p;
}

void* operator new[](std::size_t size) { return ::operator new(size); }
void* operator new[](std::size_t size, std::align_val_t a) { return ::operator new(size, a); }

void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    using namespace kv_int4;
    constexpr auto n = 256;
    float input[n]{}, out[n]{};
    for (int i = 0; i < n; ++i) input[i] = static_cast<float>(i % 16 - 8);
    BlockKVQ4Asym a[n / group_size]{};
    BlockKVQ4Sym s[n / group_size]{};
    const auto before = allocations;
    constexpr Backend backends[]{Backend::Auto, Backend::Scalar, Backend::AVX2};
    float score = 0;
    for (auto backend : backends) {
        for (int i = 0; i < 100; ++i) {
            pack_fp32_to_kv_q4_asym(input, a, n, backend);
            pack_fp32_to_kv_q4_sym(input, s, n, backend);
            unpack_kv_q4_asym_to_fp32(a, out, n, backend);
            unpack_kv_q4_sym_to_fp32(s, out, n, backend);
            score += dot_fp32_kv_q4_asym(input, a, n, backend);
            score += dot_fp32_kv_q4_sym(input, s, n, backend);
            weighted_accum_kv_q4(out, 0.25f, a, n, backend);
            weighted_accum_kv_q4(out, 0.25f, s, n, backend);
        }
    }
    return allocations == before && score > 0 && out[0] == -12 ? EXIT_SUCCESS : EXIT_FAILURE;
}
