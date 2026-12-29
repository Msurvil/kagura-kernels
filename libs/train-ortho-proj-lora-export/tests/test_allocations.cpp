#include "support.hpp"

#include <array>
#include <new>

#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;

void* allocate(std::size_t n) {
    ++allocations;
    if (void* ptr = std::malloc(n ? n : 1)) return ptr;
    throw std::bad_alloc();
}

void* allocate_aligned(std::size_t n, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
#ifdef _MSC_VER
    void* ptr = _aligned_malloc(n ? n : 1, a);
#else
    void* ptr = std::aligned_alloc(a, n ? ((n - 1) / a + 1) * a : a);
#endif
    if (ptr) return ptr;
    throw std::bad_alloc();
}

void release_aligned(void* ptr) noexcept {
#ifdef _MSC_VER
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}
} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate_aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate_aligned(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }

int main() {
    using namespace ortho_lora;
    constexpr Shape s{16, 5, 9};
    std::array<float, 80> w{}, backup{};
    std::array<float, 144> u{};
    std::array<float, 16> x{};
    std::array<float, 5> y{};
    std::array<double, 9> scratch{};
    w.fill(0.125f);
    x.fill(1.f);
    for (std::size_t i = 0; i < s.rank; ++i) u[i * s.rank + i] = 1.f;
    auto layer = factorize("q", s, w, u, 1.f);
    const auto before = allocations;
    for (int iteration = 0; iteration < 32; ++iteration) {
        factorize_into(s, w, u, 1.f, layer.a, layer.b);
        matvec(layer, 9.f, w, x, y, scratch);
        WeightEdit edit(layer, w, backup);
        edit.apply(9.f);
        CHECK(w.front() == 0);
        edit.apply(-9.f);
        CHECK(y.back() == 0.875f && w.front() == 0.125f);
    }
    CHECK(allocations == before);
}
