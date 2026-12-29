#include "test_support.hpp"

#include <limits>
#include <new>

#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {

std::size_t allocations = 0;

void* allocate(std::size_t bytes, std::size_t alignment = 0) {
    ++allocations;
    bytes = bytes == 0 ? 1 : bytes;
    void* result = nullptr;
    if (alignment == 0) {
        result = std::malloc(bytes);
    } else {
#ifdef _MSC_VER
        result = _aligned_malloc(bytes, alignment);
#else
        const auto mask = alignment - 1;
        if (bytes <= std::numeric_limits<std::size_t>::max() - mask) {
            result = std::aligned_alloc(alignment, (bytes + mask) & ~mask);
        }
#endif
    }
    if (!result) {
        throw std::bad_alloc();
    }
    return result;
}

void release_aligned(void* p) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}

template<class T>
void check_calls(std::size_t n, std::size_t block, qhr::Backend backend) {
    const qhr::Plan<T> plain(n, block, std::nullopt, backend);
    const qhr::Plan<T> seeded(n, block, 1234, backend);
    auto row = test::samples<T>(n);
    const auto start = allocations;
    for (int i = 0; i < 100; ++i) {
        plain.forward(row);
        plain.inverse(row);
        seeded.forward(row);
        seeded.inverse(row);
    }
    test::check(allocations == start);
    test::check(std::isfinite(row[0]));
}

} // namespace

void* operator new(std::size_t n) { return ::allocate(n); }
void* operator new[](std::size_t n) { return ::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return ::allocate(n, static_cast<std::size_t>(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return ::allocate(n, static_cast<std::size_t>(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { ::release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { ::release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { ::release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { ::release_aligned(p); }

int main() {
    const auto before = allocations;
    ::operator delete(::operator new(1));
    test::check(allocations == before + 1);
    for (auto backend : test::backends) {
        ::check_calls<float>(64, 64, backend);
        ::check_calls<double>(1024, 1024, backend);
        ::check_calls<float>(5120, 128, backend);
        ::check_calls<double>(2304, 128, backend);
    }
}
