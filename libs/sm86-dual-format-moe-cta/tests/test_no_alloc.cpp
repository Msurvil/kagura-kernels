// SPDX-License-Identifier: MIT
#include "workload.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::size_t calls = 0;
bool observing = false;
void observe() noexcept { if (observing) ++calls; }
} // namespace

// Also catch direct uses of C allocation from the static library on ELF.
#ifdef SM86_WRAP_ALLOC
extern "C" {
void* __real_malloc(std::size_t);
void* __real_calloc(std::size_t, std::size_t);
void* __real_realloc(void*, std::size_t);
void* __real_aligned_alloc(std::size_t, std::size_t);
void* __wrap_malloc(std::size_t n) { observe(); return __real_malloc(n); }
void* __wrap_calloc(std::size_t n, std::size_t s) { observe(); return __real_calloc(n, s); }
void* __wrap_realloc(void* p, std::size_t n) { observe(); return __real_realloc(p, n); }
void* __wrap_aligned_alloc(std::size_t a, std::size_t n) { observe(); return __real_aligned_alloc(a, n); }
}
#endif

void* operator new(std::size_t n) {
    observe();
    if (auto p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }
void* operator new(std::size_t n, std::align_val_t alignment) {
    observe();
    const auto a = static_cast<std::size_t>(alignment);
    if (!n) n = a;
    if (n > SIZE_MAX - (a - 1)) throw std::bad_alloc();
#ifdef _MSC_VER
    if (auto p = _aligned_malloc(n, a)) return p;
#else
    if (auto p = std::aligned_alloc(a, (n + a - 1) / a * a)) return p;
#endif
    throw std::bad_alloc();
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

int main() {
    using namespace sm86;
    workload::Data data(8);
    DualSlotTable table(data.p, data.slots);
    std::array<float, QK_K> x{}, y{};
    x.fill(1.0f);
    BlockIQ2XXS hi{};
    BlockIQ1S lo{};
    observing = true;
    // Positive control using an explicit call so allocation elision cannot hide it.
    void* (*volatile allocate)(std::size_t) = ::operator new;
    ::operator delete(allocate(8));
    if (!calls) return 2;
    calls = 0;
    bool ok = quantize(x, hi) && quantize(x, lo);
    dequantize(hi, y);
    dequantize(lo, y);
    for (unsigned i = 0; i < 8; ++i) {
        ok = ok && table.set(i, 0, {Format::IQ1_S, 0}) && table.valid() &&
             plan_tiles(data.p).has_value() && gemv(data.p, data.buffers());
    }
    observing = false;
    std::printf("hot path allocations: %zu\n", calls);
    return ok && calls == 0 ? 0 : 1;
}
