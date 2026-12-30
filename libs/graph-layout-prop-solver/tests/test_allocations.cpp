#include "check.hpp"

#include <atomic>
#include <limits>
#include <new>

#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace test {

std::atomic<std::size_t> calls{0};

void* allocate(std::size_t size, std::size_t alignment = 0) {
    calls.fetch_add(1, std::memory_order_relaxed);
    if (size == 0) {
        size = 1;
    }
    void* ptr = nullptr;
    if (alignment == 0) {
        ptr = std::malloc(size);
    } else {
#ifdef _MSC_VER
        ptr = ::_aligned_malloc(size, alignment);
#else
        if (size > std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
            throw std::bad_alloc();
        }
        const auto padded = (size + alignment - 1) / alignment * alignment;
        ptr = std::aligned_alloc(alignment, padded);
#endif
    }
    if (!ptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

void free_aligned(void* ptr) noexcept {
#ifdef _MSC_VER
    ::_aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

} // namespace test

void* operator new(std::size_t n) { return ::test::allocate(n); }
void* operator new[](std::size_t n) { return ::test::allocate(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

void* operator new(std::size_t n, std::align_val_t a) {
    return ::test::allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return ::test::allocate(n, static_cast<std::size_t>(a));
}
void operator delete(void* p, std::align_val_t) noexcept { ::test::free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { ::test::free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { ::test::free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { ::test::free_aligned(p); }

int main() {
    const std::array nodes{A::row, A::all, A::all, A::blocked | A::column, A::column};
    const glp::Edge edges[]{{0, 1, 8}, {0, 2, 9}, {1, 3, 2}, {2, 3, 1}, {3, 4, 6}};
    const glp::Plan plan(nodes, edges);
    const auto before = ::test::calls.load();
    glp::Workspace work(plan);
    std::array<L, 5> out{};
    const auto prepared = ::test::calls.load();
    CHECK(prepared > before);
    for (int i = 0; i < 1000; ++i) {
        const auto cost = plan.solve(out, work, i % 2 ? O::bytes : O::transposes);
        CHECK(cost == ::test::score(out, edges));
    }
    CHECK(::test::calls.load() == prepared);
    return 0;
}
