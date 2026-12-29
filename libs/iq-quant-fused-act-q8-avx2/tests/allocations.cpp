// SPDX-License-Identifier: MIT
#include "check.hpp"
#include "iq_quant/fused_swiglu_q8.hpp"

#include <array>
#include <atomic>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> allocations{0};

void* counted(void* p) {
    if (!p) {
        throw std::bad_alloc{};
    }
    ++allocations;
    return p;
}
} // namespace

void* operator new(std::size_t n) { return counted(std::malloc(n ? n : 1)); }
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

void* operator new(std::size_t n, std::align_val_t a) {
    const auto alignment = static_cast<std::size_t>(a);
#ifdef _MSC_VER
    return counted(_aligned_malloc(n ? n : 1, alignment));
#else
    void* p = nullptr;
    if (posix_memalign(&p, alignment, n ? n : 1) != 0) {
        throw std::bad_alloc{};
    }
    return counted(p);
#endif
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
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

void check_allocations() {
    using namespace iq_quant;
    constexpr std::size_t blocks = 8 * kBlocksPerRow;
    std::array<float, blocks * kBlockSize> gate, up, tmp;
    BlockQ8K out[blocks];
    up.fill(-1.25f);
    const auto before = allocations.load();
    for (Backend mode : {Backend::Auto, Backend::Scalar, Backend::AVX2_FMA}) {
        gate.fill(0.75f);
        fused_swiglu_q8(gate.data(), up.data(), out, blocks, mode);
        swiglu_f32(gate.data(), up.data(), tmp.data(), blocks, mode);
        quantize_q8k(tmp.data(), out, blocks, mode);
        fused_swiglu_q8_inplace(gate.data(), up.data(), blocks, mode);
    }
    CHECK(allocations.load() == before);
}
