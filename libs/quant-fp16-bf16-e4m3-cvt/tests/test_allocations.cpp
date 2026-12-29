#include "check.hpp"

#include <new>
#if defined(_WIN32)
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;
}

void* operator new(std::size_t size) {
    ++allocations;
    if (void* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc{};
}

void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

void* operator new(std::size_t size, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
#if defined(_WIN32)
    if (void* p = _aligned_malloc(size ? size : 1, a)) return p;
#else
    const auto bytes = size ? ((size + a - 1) / a) * a : a;
    if (void* p = std::aligned_alloc(a, bytes)) return p;
#endif
    throw std::bad_alloc{};
}

void* operator new[](std::size_t size, std::align_val_t a) { return ::operator new(size, a); }
void operator delete(void* p, std::align_val_t) noexcept {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    const auto before = allocations;
    test::each_pair([]<fp_cvt::format From, fp_cvt::format To> {
        std::array<fp_cvt::storage_t<From>, 1031> in{};
        std::array<fp_cvt::storage_t<To>, 1031> out{};
        for (std::size_t i = 0; i < in.size(); ++i) in[i] = static_cast<fp_cvt::storage_t<From>>(i);
        for (auto path : {fp_cvt::backend::automatic, fp_cvt::backend::scalar, fp_cvt::backend::avx2}) {
            for (std::size_t n : {1u, 7u, 8u, 9u, 1024u, 1031u}) {
                const auto ok = fp_cvt::convert<To, From>(in.data(), out.data(), n, path);
                CHECK(ok == (path != fp_cvt::backend::avx2 || fp_cvt::avx2_available()));
            }
        }
    });
    CHECK(allocations == before);
}
