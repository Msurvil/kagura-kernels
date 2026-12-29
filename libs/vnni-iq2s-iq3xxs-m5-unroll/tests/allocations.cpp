#include <cstddef>
#include <cstdlib>
#include <limits>
#include <new>

#if defined(_MSC_VER)
#include <malloc.h>
#endif

// This test executable is single-threaded. Count allocations during gemv only.
namespace audit {
bool active = false;
std::size_t count = 0;
}

void* operator new(std::size_t n) {
    if (audit::active) ++audit::count;
    if (auto* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc{};
}

void* operator new(std::size_t n, std::align_val_t a) {
    if (audit::active) ++audit::count;
    const auto alignment = static_cast<std::size_t>(a);
    if (!n) n = 1;
#if defined(_MSC_VER)
    if (auto* p = _aligned_malloc(n, alignment)) return p;
#else
    if (n <= std::numeric_limits<std::size_t>::max() - alignment + 1) {
        const auto size = ((n + alignment - 1) / alignment) * alignment;
        if (auto* p = std::aligned_alloc(alignment, size)) return p;
    }
#endif
    throw std::bad_alloc{};
}

void* operator new[](std::size_t n) { return ::operator new(n); }
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }

void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }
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
