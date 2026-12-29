#include "check.hpp"
#include <numa_alloc/portable_aligned_buffer.hpp>

#include <cstdlib>
#include <new>
#include <utility>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace test {
std::size_t allocations = 0;
}

void* operator new(std::size_t size) {
    ++test::allocations;
    if (void* p = std::malloc(size == 0 ? 1 : size)) {
        return p;
    }
    throw std::bad_alloc{};
}

void* operator new(std::size_t size, std::align_val_t value) {
    ++test::allocations;
    const auto alignment = static_cast<std::size_t>(value);
    void* p = nullptr;
#ifdef _WIN32
    p = ::_aligned_malloc(size == 0 ? 1 : size, alignment);
#else
    if (::posix_memalign(&p, alignment, size == 0 ? 1 : size) != 0) {
        throw std::bad_alloc{};
    }
#endif
    if (!p) {
        throw std::bad_alloc{};
    }
    return p;
}

void* operator new[](std::size_t size) { return ::operator new(size); }
void* operator new[](std::size_t size, std::align_val_t a) { return ::operator new(size, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _WIN32
    ::_aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    using numa_alloc::PortableAlignedBuffer;
    PortableAlignedBuffer buffer(1024 * 1024 + 13, {.PreferLargePages = true, .LockInRam = true});
    const auto before = test::allocations;
    for (unsigned i = 0; i < 200; ++i) {
        PortableAlignedBuffer moved(std::move(buffer));
        moved.prefault_pages();
        moved.prefault_pages(257);
        CHECK(moved.actual_alignment() >= 64);
        moved.bytes()[i] = static_cast<std::byte>(i);
        buffer = std::move(moved);
        CHECK(buffer.data()[i] == static_cast<std::byte>(i));
    }
    CHECK(before == test::allocations);
}
