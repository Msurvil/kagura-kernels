#include <fpverify/metrics.hpp>

#include <cstdlib>
#include <iostream>
#include <new>
#include <vector>

#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::size_t calls{};
}

void* operator new(std::size_t bytes) {
    ++calls;
    if (void* p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc();
}

void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

void* operator new(std::size_t n, std::align_val_t alignment) {
    ++calls;
    const auto a = static_cast<std::size_t>(alignment);
#ifdef _MSC_VER
    if (void* p = _aligned_malloc(n ? n : 1, a)) return p;
#else
    if (void* p = std::aligned_alloc(a, n ? ((n - 1) / a + 1) * a : a)) return p;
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
    using namespace fpverify;
    const std::vector<float> p(131075, 1), q(131075, 2);
    if (calls < 2) return 1;
    for (auto backend : {Backend::Scalar, Backend::Auto, Backend::AVX2}) {
        if (backend == Backend::AVX2 && !avx2_available()) continue;
        const auto before = calls;
        double checksum = 0;
        for (int i = 0; i < 64; ++i) {
            checksum += vector_metrics(p, q, backend).rmse;
            checksum += vector_metrics(Values(p).first(5120), Values(q).first(5120), backend).max_abs;
        }
        const auto count = calls - before;
        if (checksum != 128 || count != 0) return 1;
    }
    std::cout << "0 C++ allocations in vector_metrics\n";
}
