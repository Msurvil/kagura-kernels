#include "check.hpp"
#include "gkca/search.hpp"

#include <cstdlib>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;
}

void* operator new(std::size_t bytes) {
    ++allocations;
    if (auto* p = std::malloc(bytes == 0 ? 1 : bytes)) {
        return p;
    }
    throw std::bad_alloc{};
}

void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

void* operator new(std::size_t bytes, std::align_val_t align) {
    ++allocations;
    const auto alignment = static_cast<std::size_t>(align);
    const auto size = bytes == 0 ? 1 : bytes;
#ifdef _MSC_VER
    auto* p = _aligned_malloc(size, alignment);
#else
    const auto rounded = ((size - 1) / alignment + 1) * alignment;
    auto* p = rounded < size ? nullptr : std::aligned_alloc(alignment, rounded);
#endif
    if (p) {
        return p;
    }
    throw std::bad_alloc{};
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
    constexpr std::uint32_t axis[]{1, 2, 4, 8, 16, 32};
    std::uint8_t visited[216];
    gkca::Arm arms[6];
    const auto before = allocations;
    const gkca::Grid grid(axis, axis, axis);
    for (unsigned seed = 0; seed < 16; ++seed) {
        gkca::Search a(grid, grid.size(), gkca::CoordinateDescent{visited, seed});
        gkca::Search b(grid, grid.size(), gkca::Bandit{arms, seed, 10});
        const auto objective = [](auto s) { return 65536u / (s.tile_m * s.tile_n * s.unroll); };
        CHECK(a.run(objective).best->cost == 2);
        CHECK(b.run(objective).best->cost == 2);
    }
    CHECK(allocations == before);
    return 0;
}
