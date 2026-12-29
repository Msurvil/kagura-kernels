#include "check.hpp"

#include <array>
#include <cstdlib>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;

void* allocate(std::size_t size) {
    ++allocations;
    if (auto* ptr = std::malloc(size ? size : 1)) return ptr;
    throw std::bad_alloc();
}

void* aligned_allocate(std::size_t size, std::align_val_t a) {
    ++allocations;
    const auto alignment = static_cast<std::size_t>(a);
#ifdef _MSC_VER
    void* ptr = _aligned_malloc(size ? size : 1, alignment);
#else
    const auto n = size ? size : 1;
    void* ptr = std::aligned_alloc(alignment, (1 + (n - 1) / alignment) * alignment);
#endif
    if (ptr) return ptr;
    throw std::bad_alloc();
}

void aligned_free(void* ptr) noexcept {
#ifdef _MSC_VER
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}
} // namespace

void* operator new(std::size_t size) { return allocate(size); }
void* operator new[](std::size_t size) { return allocate(size); }
void* operator new(std::size_t size, std::align_val_t a) { return aligned_allocate(size, a); }
void* operator new[](std::size_t size, std::align_val_t a) { return aligned_allocate(size, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { aligned_free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { aligned_free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { aligned_free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { aligned_free(p); }

int main() {
    using namespace mxfp4;
    std::array<Candidate, 96> items{};
    for (std::uint32_t i = 0; i < items.size(); ++i) {
        items[i] = {i % 4, i, .04, 1.0 + (i % 7), (i % 3 + 1) * gib};
    }
    const LayerLimit limits[]{{0, 1, 5}, {1, 2}, {3, 0, 2}};
    UpgradeSelector dense(items, limits);
    const Candidate odd[]{{1, 3, .1, 3, gib - 3}, {1, 4, .2, 5, gib + 1}, {1, 5, .3, 3, 7}};
    UpgradeSelector sparse(odd);
    dense.prepare_exact(100 * gib);
    sparse.prepare_exact(3 * gib);
    const auto before = allocations;
    CHECK(before > 0);
    for (auto budget : {100 * gib, 35 * gib, 87 * gib}) {
        for (auto method : strategies) {
            CHECK(dense.select(method, budget).bytes <= budget);
            CHECK(dense.analyze(method, budget, {3}).mean_jaccard >= 0);
            CHECK(sparse.analyze(method, gib, {3}).mean_jaccard >= 0);
        }
        CHECK(dense.compare(budget).back().kl_reduction > 0);
        CHECK(sparse.compare(gib).back().kl_reduction > 0);
    }
    CHECK(allocations == before);
}
