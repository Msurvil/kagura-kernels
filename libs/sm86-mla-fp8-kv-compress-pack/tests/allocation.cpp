#include "cases.hpp"

#include <atomic>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::atomic_size_t allocations{0};

void* allocate(std::size_t size) {
    ++allocations;
    if (void* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}

void* aligned_allocate(std::size_t size, std::size_t alignment) {
    ++allocations;
    if (!size) size = 1;
#ifdef _WIN32
    void* p = _aligned_malloc(size, alignment);
#else
    if (size > SIZE_MAX - (alignment - 1)) throw std::bad_alloc();
    void* p = std::aligned_alloc(alignment, (size + alignment - 1) & ~(alignment - 1));
#endif
    if (!p) throw std::bad_alloc();
    return p;
}

void aligned_release(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return aligned_allocate(n, std::size_t(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return aligned_allocate(n, std::size_t(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { aligned_release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { aligned_release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { aligned_release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { aligned_release(p); }

#ifdef MLA_WRAP_MALLOC
extern "C" {
void* __real_malloc(std::size_t);
void* __real_calloc(std::size_t, std::size_t);
void* __real_realloc(void*, std::size_t);
void* __real_aligned_alloc(std::size_t, std::size_t);
void* __wrap_malloc(std::size_t n) {
    ++allocations;
    return __real_malloc(n);
}
void* __wrap_calloc(std::size_t n, std::size_t s) {
    ++allocations;
    return __real_calloc(n, s);
}
void* __wrap_realloc(void* p, std::size_t n) {
    ++allocations;
    return __real_realloc(p, n);
}
void* __wrap_aligned_alloc(std::size_t a, std::size_t n) {
    ++allocations;
    return __real_aligned_alloc(a, n);
}
}
#endif

int main() {
    // Check the counter before auditing first use and repeated calls.
    const auto initial = allocations.load();
    void* (*volatile probe_new)(std::size_t) = ::operator new;
    void* probe = probe_new(16);
    ::operator delete(probe);
    CHECK(allocations > initial);

    std::array<mla::Row, mla::max_rows> rows{};
    for (unsigned i = 0; i < rows.size(); ++i) rows[i] = cases::sample(i);
    std::array<mla::Slot, 11> ring{};
    mla::Row decoded{};
    std::uint32_t cursor = 0;
    const auto before = allocations.load();
    for (unsigned step = 0; step < 256; ++step) {
        CHECK(mla::pack(std::span(rows).first(1 + step % mla::max_rows), ring, cursor));
        mla::unpack(ring[0], decoded);
    }
    CHECK(allocations == before);
    CHECK(decoded.c_kv[0] != 0.0f);
}
