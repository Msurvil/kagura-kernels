#include "support.hpp"

#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;

void* allocate(std::size_t bytes) {
    ++allocations;
    if (void* p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc();
}

void* allocate_aligned(std::size_t bytes, std::align_val_t alignment_value) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment_value);
#ifdef _WIN32
    auto* p = _aligned_malloc(bytes ? bytes : 1, a);
#else
    auto* p = std::aligned_alloc(a, bytes ? (bytes + a - 1) / a * a : a);
#endif
    if (p) return p;
    throw std::bad_alloc();
}

void aligned_free(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
}

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate_aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate_aligned(n, a); }
void operator delete(void* p, std::align_val_t) noexcept { aligned_free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { aligned_free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { aligned_free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { aligned_free(p); }

using namespace test;

int main() {
    MemoryStorage io;
    auto opt = options(3, 6);
    for (auto file : {File::slab, File::wal, File::staging})
        io.image(file).reserve(static_cast<std::size_t>(opt.disk_bytes));
    Store store(io, opt);
    const auto prefix = pages({2, 2});
    auto input = pages({2, 3});
    Bytes out(alignment);

    const auto start = allocations;
    CHECK(store.checkpoint(1, prefix));
    for (unsigned i = 0; i < 100; ++i) {
        input.back() = static_cast<std::byte>(i);
        CHECK(store.checkpoint(2, input));
        CHECK(store.references(1, 0) == 3);
        CHECK(store.read(2, 1, out));
        CHECK(out.back() == input.back());
        CHECK(store.erase(2));
    }
    store.compact();
    store.recover();
    CHECK(store.page_count(1) == 2);
    CHECK(allocations == start);
}
