#include "spec_tree_kv/spec_tree_kv.hpp"
#include "check.hpp"

#include <limits>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;

void* allocate(std::size_t bytes, std::size_t alignment = 0) {
    ++allocations;
    bytes = bytes == 0 ? 1 : bytes;
    void* ptr = nullptr;
    if (alignment == 0) {
        ptr = std::malloc(bytes);
    } else {
#ifdef _MSC_VER
        ptr = _aligned_malloc(bytes, alignment);
#else
        if (bytes > std::numeric_limits<std::size_t>::max() - (alignment - 1)) {
            throw std::bad_alloc{};
        }
        ptr = std::aligned_alloc(alignment, ((bytes + alignment - 1) / alignment) * alignment);
#endif
    }
    if (!ptr) {
        throw std::bad_alloc{};
    }
    return ptr;
}

void free_aligned(void* ptr) noexcept {
#ifdef _MSC_VER
    _aligned_free(ptr);
#else
    std::free(ptr);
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
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

int main() {
    using namespace spec_tree_kv;
    const Node nodes[]{{prefix, 1}, {prefix, 0}, {1, 1}, {2, 0}};
    const Token argmax[]{0, 1, 1, 0, 0};
    const double p[]{1, 0,  0, 1,  0, 1,  1, 0,  1, 0};
    const double q[]{0, 1,  1, 0,  0, 1,  1, 0};
    const Slot slots[]{7, 2, 1, 5};
    double scratch[2]{};
    std::array<std::byte, 8 * 127> pool{};
    Philox rng(802);
    const auto before = allocations;
    for (int i = 0; i < 10000; ++i) {
        Tree tree;
        Verification result;
        CompactionPlan plan;
        std::uint8_t occupied[]{1, 1, 1, 0, 0, 1, 0, 1};
        CHECK(tree.assign(nodes) == Status::ok);
        CHECK(verify_greedy(tree, argmax, result) == Status::ok && result.length == 3);
        CHECK(verify_stochastic(tree, 2, p, q, scratch, rng, result) == Status::ok);
        CHECK(result.length == 3);
        CHECK(plan_compaction(1, slots, result.path(), occupied, plan) == Status::ok);
        CHECK(compact_kv_slots(pool, 127, plan) == Status::ok);
        CHECK(commit_slots(occupied, plan) == Status::ok);
        CHECK(occupied[3] && !occupied[5] && !occupied[7]);
    }
    CHECK(allocations == before);
    std::puts("10,000 iterations, zero C++ allocations");
}
