// SPDX-License-Identifier: MIT
#include "kv_int8.hpp"

#include <cstdio>
#include <cstdlib>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::size_t calls = 0;

void* allocate(std::size_t bytes, std::size_t alignment = 0) {
    ++calls;
    if (bytes == 0) bytes = 1;
    void* p;
    if (alignment == 0) p = std::malloc(bytes);
#ifdef _MSC_VER
    else p = _aligned_malloc(bytes, alignment);
#else
    else p = std::aligned_alloc(alignment, (bytes + alignment - 1) / alignment * alignment);
#endif
    if (!p) throw std::bad_alloc{};
    return p;
}
} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate(n, static_cast<std::size_t>(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate(n, static_cast<std::size_t>(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

#ifdef KV_WRAP_C_ALLOC
// Interpose direct calls from the static library as well as C++ new.
extern "C" {
void* __real_malloc(std::size_t);
void* __real_calloc(std::size_t, std::size_t);
void* __real_realloc(void*, std::size_t);
void* __real_aligned_alloc(std::size_t, std::size_t);
int __real_posix_memalign(void**, std::size_t, std::size_t);
void* __wrap_malloc(std::size_t n) { ++calls; return __real_malloc(n); }
void* __wrap_calloc(std::size_t n, std::size_t s) { ++calls; return __real_calloc(n, s); }
void* __wrap_realloc(void* p, std::size_t n) { ++calls; return __real_realloc(p, n); }
void* __wrap_aligned_alloc(std::size_t a, std::size_t n) { ++calls; return __real_aligned_alloc(a, n); }
int __wrap_posix_memalign(void** p, std::size_t a, std::size_t n) {
    ++calls;
    return __real_posix_memalign(p, a, n);
}
}
#endif

namespace {
using namespace kv_int8;

template<std::size_t D>
float exercise(Backend b) {
    float x[D], out[D];
    Sym<D> s[4];
    Asym<D> a[4];
    float result = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = 0; j < D; ++j)
            x[j] = static_cast<float>(j) / D - static_cast<float>(i) * 0.25f;
        pack_kv_int8_sym(x, s[i], b);
        pack_kv_int8_asym(x, a[i], b);
        unpack_kv_int8_sym(s[i], out, b);
        result += dot_q_f32_k_i8_sym(x, s[i], b) + dot_q_i8_k_i8_sym(s[0], s[i], b);
        accum_v_i8(out, -0.5f, s[i], b);
        result += out[0];
        unpack_kv_int8_asym(a[i], out, b);
        result += dot_q_f32_k_i8_asym(x, a[i], b);
        accum_v_i8(out, 0.5f, a[i], b);
        result += out[1];
    }
    attention_decode_i8(x, s, s, 4, out, 0.1f, b);
    result += out[0];
    attention_decode_i8(x, a, a, 4, out, 0.1f, b);
    return result + out[0];
}
} // namespace

int main() {
    const auto before = calls;
    float result = 0;
    constexpr Backend targets[]{Backend::Auto, Backend::Scalar, Backend::AVX2, Backend::AVXVNNI};
    for (auto b : targets) {
        for (int i = 0; i < 32; ++i) {
            result += exercise<64>(b) + exercise<128>(b) + exercise<192>(b) + exercise<256>(b);
        }
    }
    const auto total = calls - before;
    std::printf("Hot-path allocation calls %zu\n", total);
    return total == 0 && std::isfinite(result) ? 0 : 1;
}
