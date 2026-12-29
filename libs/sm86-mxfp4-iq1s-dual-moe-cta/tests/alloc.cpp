#include "fixture.hpp"

#include <cstdlib>
#include <new>
#if defined(_MSC_VER)
#include <malloc.h>
#endif

namespace {
std::size_t calls = 0;

void* checked(void* p) {
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}
} // namespace

// Count C++ allocations, including aligned and array forms. The Linux link
// also intercepts direct C allocator calls from the statically linked library.
void* operator new(std::size_t n) {
    ++calls;
    return checked(std::malloc(n ? n : 1));
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

void* operator new(std::size_t n, std::align_val_t alignment) {
    ++calls;
    const auto a = static_cast<std::size_t>(alignment);
#if defined(_MSC_VER)
    return checked(_aligned_malloc(n ? n : 1, a));
#else
    if (n > std::size_t(-1) - a) {
        throw std::bad_alloc();
    }
    return checked(std::aligned_alloc(a, n ? (n + a - 1) / a * a : a));
#endif
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p, std::align_val_t) noexcept {
#if defined(_MSC_VER)
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

#ifdef AUDIT_C_ALLOC
extern "C" {
void* __real_malloc(std::size_t);
void* __real_calloc(std::size_t, std::size_t);
void* __real_realloc(void*, std::size_t);
void* __real_aligned_alloc(std::size_t, std::size_t);
void* __wrap_malloc(std::size_t n) {
    ++calls;
    return __real_malloc(n);
}
void* __wrap_calloc(std::size_t n, std::size_t s) {
    ++calls;
    return __real_calloc(n, s);
}
void* __wrap_realloc(void* p, std::size_t n) {
    ++calls;
    return __real_realloc(p, n);
}
void* __wrap_aligned_alloc(std::size_t a, std::size_t n) {
    ++calls;
    return __real_aligned_alloc(a, n);
}
}
#endif

int main() {
    calls = 0;
    fixture::Data data({1, 2, 2, 1});
    const auto batch = data.batch();
    if (calls == 0) {
        std::fputs("allocation counter was not triggered by fixture setup\n", stderr);
        return 1;
    }
    calls = 0;
    const bool ok = dual_moe::gemv_cpu(batch) && dual_moe::reference(batch);
    if (!ok || calls != 0) {
        std::fprintf(stderr, "allocation audit failed, %zu allocator calls\n", calls);
        return 1;
    }
    return 0;
}
