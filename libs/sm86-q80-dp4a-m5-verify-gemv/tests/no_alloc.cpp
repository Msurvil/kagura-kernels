#include "q80/gemv.hpp"

#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::atomic<unsigned> allocations{0};
}

void* operator new(std::size_t n) {
    ++allocations;
    if (auto* p = std::malloc(n == 0 ? 1 : n)) return p;
    throw std::bad_alloc{};
}

void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

void* operator new(std::size_t n, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
    if (n == 0) n = 1;
#ifdef _WIN32
    void* p = _aligned_malloc(n, a);
#else
    if (n > static_cast<std::size_t>(-1) - (a - 1)) throw std::bad_alloc{};
    void* p = std::aligned_alloc(a, (n + a - 1) / a * a);
#endif
    if (p) return p;
    throw std::bad_alloc{};
}

void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    std::array<float, 8 * 160> data{};
    std::array<q80::Block, 8 * 5> packed{};
    std::array<float, 8 * 8> output{};
    data.fill(127.0f);
    const auto before = allocations.load();
    for (int repeat = 0; repeat < 32; ++repeat) {
        if (!q80::quantize(data, packed)) return 1;
        for (int m = 1; m <= 8; ++m) {
            if (!q80::reference({m, 8, 160}, packed, packed, output)) return 1;
        }
    }
    const auto count = allocations.load() - before;
    std::printf("C++ heap allocations during packing and GEMV: %u\n", count);
    return count == 0 && output.back() == 127 * 127 * 160 ? 0 : 1;
}
