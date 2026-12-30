#include "support.hpp"

#include <atomic>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace test {
std::atomic<std::size_t> allocations{0};
}

void* operator new(std::size_t bytes) {
    ++test::allocations;
    if (void* p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc{};
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

void* operator new(std::size_t bytes, std::align_val_t alignment) {
    ++test::allocations;
    const auto a = static_cast<std::size_t>(alignment);
#ifdef _MSC_VER
    void* p = _aligned_malloc(bytes ? bytes : 1, a);
#else
    void* p = std::aligned_alloc(a, bytes ? ((bytes - 1) / a + 1) * a : a);
#endif
    if (p) return p;
    throw std::bad_alloc{};
}
void* operator new[](std::size_t bytes, std::align_val_t a) { return ::operator new(bytes, a); }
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
    const auto initial = test::allocations.load();
    u64 visits = 0;
    for (u32 i = 1; i <= 64; ++i) {
        const auto mm = gt::solve(gt::Matmul{97, 47, 19 + i});
        const auto conv = gt::solve(gt::Conv2D{8, i, 33, 71, 3, 3});
        CHECK(mm && conv);
        for (const auto& plan : {mm, conv})
            gt::for_each_tile(plan, [&](gt::Block) { ++visits; });
    }
    CHECK(visits > 128);
    CHECK(test::allocations.load() == initial);
    return 0;
}
