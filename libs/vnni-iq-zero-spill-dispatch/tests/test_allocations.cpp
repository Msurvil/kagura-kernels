#include "test_support.hpp"
#include <new>

#if defined(_MSC_VER)
#include <malloc.h>
#endif

namespace {
unsigned allocations;
}

void* operator new(std::size_t n) {
    ++allocations;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc{};
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

void* operator new(std::size_t n, std::align_val_t align) {
    ++allocations;
    const auto a = static_cast<std::size_t>(align);
#if defined(_MSC_VER)
    void* p = _aligned_malloc(n ? n : 1, a);
#else
    void* p = std::aligned_alloc(a, n ? ((n + a - 1) / a) * a : a);
#endif
    if (p) return p;
    throw std::bad_alloc{};
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p, std::align_val_t) noexcept {
#if defined(_MSC_VER)
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    for (auto f : vnni_iq::formats) {
        test::Data d(f, 7, 18, 1073);
        const auto before = allocations;
        for (unsigned i = 0; i < 10; ++i) {
            d.repack();
            auto p = d.problem();
            for (unsigned m = 1; m <= 18; ++m) {
                p.tokens = m;
                CHECK(vnni_iq::gemv(f, p) == vnni_iq::Status::ok);
            }
        }
        CHECK(allocations == before);
    }
}
