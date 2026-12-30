#include "gpcut/partition.hpp"
#include "check.hpp"

#include <atomic>
#include <cstdlib>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace test {
std::atomic<std::size_t> calls{0};

void aligned_free(void* p) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace test

void* operator new(std::size_t bytes) {
    ++test::calls;
    if (void* p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc{};
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

void* operator new(std::size_t bytes, std::align_val_t alignment) {
    ++test::calls;
    const auto a = static_cast<std::size_t>(alignment);
#ifdef _MSC_VER
    void* p = _aligned_malloc(bytes ? bytes : 1, a);
#else
    const auto blocks = (bytes ? bytes - 1 : 0) / a + 1;
    if (blocks > static_cast<std::size_t>(-1) / a) throw std::bad_alloc{};
    void* p = std::aligned_alloc(a, blocks * a);
#endif
    if (p) return p;
    throw std::bad_alloc{};
}
void* operator new[](std::size_t bytes, std::align_val_t a) { return ::operator new(bytes, a); }
void operator delete(void* p, std::align_val_t) noexcept { test::aligned_free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { test::aligned_free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::aligned_free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::aligned_free(p); }

int main() {
    const gpcut::Cost costs[]{1, 4, 9, 2, 0, 1, 6, 7, 1, 9, 3, 4};
    const gpcut::Edge edges[]{{0, 1, 3}, {0, 2, 1}, {1, 3, 6}, {2, 3, 3}};
    gpcut::Index placement[6]{};
    gpcut::Cost load[3]{};
    const auto initial = test::calls.load();
    gpcut::Workspace workspace(6, 4);
    const auto before = test::calls.load();
    CHECK(before > initial);
    for (gpcut::Cost i = 0; i < 100; ++i) {
        CHECK(workspace.partition({2, costs, edges, i}, placement, std::span{load}.first(2)));
        CHECK(workspace.partition({3, costs, edges, i}, std::span{placement}.first(4), load));
        CHECK(!workspace.partition({2, costs, edges}, {}, load));
    }
    CHECK(test::calls.load() == before);
    return 0;
}
