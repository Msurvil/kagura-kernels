#include "check.hpp"

#include <new>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace test {
std::size_t allocations = 0;
}

void* operator new(std::size_t bytes) {
    ++test::allocations;
    if (void* p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc{};
}

void* operator new(std::size_t bytes, std::align_val_t alignment) {
    ++test::allocations;
    const auto a = static_cast<std::size_t>(alignment);
    if (!bytes) bytes = 1;
#if defined(_WIN32)
    if (void* p = _aligned_malloc(bytes, a)) return p;
#else
    if (bytes > std::numeric_limits<std::size_t>::max() - (a - 1)) throw std::bad_alloc{};
    if (void* p = std::aligned_alloc(a, (bytes + a - 1) & ~(a - 1))) return p;
#endif
    throw std::bad_alloc{};
}

void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    constexpr std::size_t n = 256;
    std::array<gla::Tensor, n> tensors{};
    std::array<gla::Use, n> uses{};
    std::array<gla::Interval, n> ranges{};
    std::array<gla::Scratch, n> work{};
    std::array<std::size_t, n> offsets{};
    for (std::size_t i = 0; i < n; ++i) {
        tensors[i] = {3 + i % 7, i, 16};
        uses[i] = {i, i + 4};
    }
    const auto before = test::allocations;
    for (int i = 0; i < 64; ++i) {
        CHECK(gla::analyze(n + 3, tensors, uses, ranges) == gla::Status::ok);
        const auto result = gla::plan(ranges, offsets, work, 32);
        CHECK(result.status == gla::Status::ok && result.peak_bytes > result.lower_bound);
    }
    CHECK(test::allocations == before);
    return 0;
}
