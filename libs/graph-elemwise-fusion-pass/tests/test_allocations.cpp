#include "check.hpp"

#include <new>
#if defined(_MSC_VER)
#include <malloc.h>
#endif

namespace test {
std::size_t allocations = 0;
}

void* operator new(std::size_t size) {
    ++test::allocations;
    if (void* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

void* operator new(std::size_t size, std::align_val_t alignment) {
    ++test::allocations;
    const auto a = static_cast<std::size_t>(alignment);
#if defined(_MSC_VER)
    void* p = _aligned_malloc(size ? size : 1, a);
#else
    if (size > SIZE_MAX - (a - 1)) throw std::bad_alloc();
    void* p = std::aligned_alloc(a, size ? (size + a - 1) / a * a : a);
#endif
    if (p) return p;
    throw std::bad_alloc();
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

int main() {
    using namespace gef;
    const Node nodes[]{test::op, test::barrier, test::barrier, test::op,
                       test::input, test::op, test::op, test::barrier, test::op};
    const Edge edges[]{{0, 3}, {1, 2}, {2, 3}, {4, 5}, {4, 6}, {5, 7}, {7, 8}, {6, 8}};
    const Edge cycle[]{{1, 2}, {2, 1}};
    Planner planner(9, 8);
    const auto before = test::allocations;
    CHECK(before > 0);
    for (int i = 0; i < 1000; ++i) {
        const auto p = planner.plan(nodes, edges);
        CHECK(p.status == Status::ok && p.vertical_merges == 1 && p.horizontal_merges == 1);
        CHECK(planner.plan(nodes, cycle).status == Status::cycle);
        CHECK(planner.plan({}, {}).status == Status::ok);
    }
    CHECK(test::allocations == before);
    return 0;
}
