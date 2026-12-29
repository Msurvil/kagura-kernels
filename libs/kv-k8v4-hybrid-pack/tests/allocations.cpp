// SPDX-License-Identifier: MIT
#include <k8v4/k8v4.hpp>

#include <array>
#include <cmath>
#include <cstdlib>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;
}

void* operator new(std::size_t size) {
    ++allocations;
    if (void* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}

void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

void* operator new(std::size_t size, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
#ifdef _MSC_VER
    void* p = _aligned_malloc(size ? size : 1, a);
#else
    void* p = std::aligned_alloc(a, size ? (size + a - 1) / a * a : a);
#endif
    if (!p) throw std::bad_alloc();
    return p;
}

void* operator new[](std::size_t size, std::align_val_t a) { return ::operator new(size, a); }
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

int main() {
    using namespace k8v4;
    constexpr std::size_t d = 256, count = d * 17;
    std::array<float, count> src{}, dst{};
    std::array<float, d> q{}, out{};
    std::array<BlockK8, count / block_size> k{};
    std::array<BlockV4, count / block_size> v{};
    for (std::size_t i = 0; i < count; ++i) src[i] = static_cast<float>(i % 113) / 113.0f;
    q.fill(0.125f);
    const auto before = allocations;
    for (const auto backend : {Backend::Auto, Backend::Scalar, Backend::AVX2}) {
        for (int iteration = 0; iteration < 8; ++iteration) {
            if (!pack_k8(src, k, backend) || !pack_v4(src, v, backend) ||
                !unpack_k8(k, dst, backend) || !unpack_v4(v, dst, backend) ||
                !std::isfinite(dot_q_k8(src, k, backend)) || !accum_v4(v, 0.25f, dst, backend) ||
                !attention_decode_k8v4(q, k, v, out, backend) || !std::isfinite(out[0])) return 1;
        }
    }
    return before == allocations ? 0 : 1;
}
