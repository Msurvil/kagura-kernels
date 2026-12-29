#include "test_support.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>

#if defined(_WIN32)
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

void free_aligned(void* p) noexcept {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

constexpr std::size_t blob = 8 * 1024 * 1024;
alignas(64) std::byte src[blob + 128], dst[blob + 128];

} // namespace

void* operator new(std::size_t n) {
    return counted(std::malloc(n ? n : 1));
}

void* operator new(std::size_t n, std::align_val_t alignment) {
    const auto a = static_cast<std::size_t>(alignment);
    n = n ? n : 1;
#if defined(_WIN32)
    return counted(_aligned_malloc(n, a));
#else
    if (n > std::numeric_limits<std::size_t>::max() - (a - 1)) {
        throw std::bad_alloc{};
    }
    return counted(std::aligned_alloc(a, (n + a - 1) & ~(a - 1)));
#endif
}

void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

int main() {
    // Make each pointer observable even in optimized builds, and check that
    // both ordinary and over-aligned allocations reach the audit.
    const auto initial = allocations.load();
    void* volatile ordinary = ::operator new(1);
    ::operator delete(ordinary);
    constexpr auto alignment = std::align_val_t{64};
    void* volatile aligned = ::operator new[](64, alignment);
    ::operator delete[](aligned, alignment);
    if (allocations.load() != initial + 2) {
        std::fputs("Allocation counter self-check failed\n", stderr);
        return 1;
    }

    std::memset(src, 0xcc, sizeof(src));
    for (auto [name, copy] : test::copiers) {
        const auto before = allocations.load();
        for (std::size_t i = 0; i < 64; ++i) {
            copy(dst + i, src + 63 - i, i);
            copy(dst + 63 - i, src + i, 1024 + i);
        }
        copy(dst, src, blob);
        copy(dst + 1, src + 7, blob + 13);
        if (allocations.load() != before || std::memcmp(dst + 1, src + 7, blob + 13) != 0) {
            std::fprintf(stderr, "%s allocated or produced incorrect output\n", name);
            return 1;
        }
    }
    return 0;
}
