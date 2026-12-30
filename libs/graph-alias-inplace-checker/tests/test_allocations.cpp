#include "check.hpp"

#include <cstdlib>
#include <limits>
#include <new>

#if defined(_MSC_VER)
#include <malloc.h>
#endif

namespace test {

std::size_t allocations = 0;

void* allocate(std::size_t bytes, std::size_t alignment = 0) {
    ++allocations;
    if (!bytes) bytes = 1;
    void* p = nullptr;
    if (!alignment) {
        p = std::malloc(bytes);
    } else {
#if defined(_MSC_VER)
        p = _aligned_malloc(bytes, alignment);
#else
        const auto mask = alignment - 1;
        if (bytes > (std::numeric_limits<std::size_t>::max)() - mask) throw std::bad_alloc();
        p = std::aligned_alloc(alignment, (bytes + mask) & ~mask);
#endif
    }
    if (!p) throw std::bad_alloc();
    return p;
}

void free_aligned(void* p) noexcept {
#if defined(_MSC_VER)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

} // namespace test

void* operator new(std::size_t n) { return test::allocate(n); }
void* operator new[](std::size_t n) { return test::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return test::allocate(n, std::size_t(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return test::allocate(n, std::size_t(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::free_aligned(p); }

int main() {
    using enum ga::Mode;
    ga::Graph graph;
    const auto x = graph.add_buffer(256);
    const auto y = graph.add_buffer(256);
    const auto z = graph.add_buffer(256);
    const auto op = graph.add_op({{x, read}, {y, read}, {z, write}}, {{0, 2}, {1, 2}});
    for (std::uint64_t i = 0; i < 256; i += 16) {
        graph.add_op({{graph.slice(x, i, 16), write}});
    }
    graph.observe(x);
    graph.observe(y);
    const ga::Verifier verifier(graph);
    const auto baseline = test::allocations;
    CHECK(baseline > 0);
    for (int i = 0; i < 4096; ++i) {
        std::size_t uses = 0;
        verifier.for_each_use(x, [&](ga::AliasUse) { ++uses; });
        CHECK(uses == 18);
        CHECK(verifier.check(op, {0, 2}).safe());
        CHECK(verifier.check(op, {1, 2}).reason == ga::Reason::lost_input);
        CHECK(!verifier.check(op, {2, 1}).safe());
        CHECK(!ga::describe(verifier.check({}, {0, 2}).reason).empty());
    }
    CHECK(test::allocations == baseline);
    return 0;
}
