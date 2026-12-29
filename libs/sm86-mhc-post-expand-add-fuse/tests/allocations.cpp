#include "data.hpp"

#include <cstdlib>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
bool auditing = false;
std::size_t calls = 0;

void* allocate(std::size_t n, std::size_t alignment = 0) {
    if (auditing) ++calls;
    if (!n) n = 1;
    void* p;
    if (alignment) {
#ifdef _WIN32
        p = _aligned_malloc(n, alignment);
#else
        if (n > std::numeric_limits<std::size_t>::max() - (alignment - 1)) throw std::bad_alloc();
        p = std::aligned_alloc(alignment, (n + alignment - 1) / alignment * alignment);
#endif
    } else {
        p = std::malloc(n);
    }
    if (!p) throw std::bad_alloc();
    return p;
}

void release_aligned(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate(n, std::size_t(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }

int main() {
    sample::Data data(mhc::max_tokens);
    auto op = data.views().layer();
    const auto scratch = data.views().scratch;

    auditing = true;
    bool ok = true;
    for (int i = 0; i < 4; ++i) {
        ok &= mhc::fused(op);
        ok &= mhc::split(op, scratch);
        op.mix = {};
    }
    ok &= !mhc::fused({});
    ok &= !mhc::split(op, {});
    auditing = false;
    if (calls || !ok) {
        std::fprintf(stderr, "unexpected allocation count %zu or invalid result\n", calls);
        return 1;
    }
    return 0;
}
