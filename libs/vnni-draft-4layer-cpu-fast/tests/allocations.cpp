#include "reference.hpp"
#include "../bench/fixture.hpp"

#include <atomic>
#include <cstdlib>
#include <new>
#include <stdexcept>
#if defined(_WIN32)
#include <malloc.h>
#endif

namespace {
std::atomic<bool> auditing{false};
std::atomic<std::size_t> allocations{0};

void* allocate(std::size_t size, std::size_t alignment = 0) {
    if (auditing.load(std::memory_order_relaxed))
        allocations.fetch_add(1, std::memory_order_relaxed);
    if (!size) size = 1;
    void* p = nullptr;
    if (!alignment) p = std::malloc(size);
    else {
#if defined(_WIN32)
        p = _aligned_malloc(size, alignment);
#else
        if (posix_memalign(&p, alignment, size) != 0) p = nullptr;
#endif
    }
    if (!p) throw std::bad_alloc();
    return p;
}

void aligned_free(void* p) noexcept {
#if defined(_WIN32)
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
void operator delete(void* p, std::align_val_t) noexcept { aligned_free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { aligned_free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { aligned_free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { aligned_free(p); }

void audit_allocations() {
    using namespace vnni_draft;
    Model model({2048, 193, 3, 32, 259, 12});
    fixture::fill(model);
    Session session(model, {20, 32});
    const std::uint32_t prefix[]{2, 17};
    const std::uint32_t ids[]{0, 1, 17, 29, 31, 80, 99, 258};
    auditing = true;
    ::operator delete(::operator new(13));
    const auto probes = allocations.exchange(0);
    for (int i = 0; i < 3; ++i) {
        session.rewind();
        session.prefill(prefix);
        session.step(1, {64});
        session.draft(3, 6, 0, {8, ids});
        session.rewind(2);
        session.draft(1, 4, 1, {4});
    }
    auditing = false;
    if (probes != 1 || allocations != 0 || session.position() != 3)
        throw std::runtime_error("allocation audit failed");
}
