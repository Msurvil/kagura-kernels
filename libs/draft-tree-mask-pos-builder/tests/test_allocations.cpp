#include "check.hpp"

#include <draft_tree/presets.hpp>

#include <array>
#include <atomic>
#include <cstdlib>
#include <limits>
#include <new>

#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace test {
constinit std::atomic<std::size_t> allocations{0};
}

void* operator new(std::size_t size) {
    ++test::allocations;
    if (void* ptr = std::malloc(size == 0 ? 1 : size)) {
        return ptr;
    }
    throw std::bad_alloc{};
}

void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { ::operator delete(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { ::operator delete(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { ::operator delete(ptr); }

void* operator new(std::size_t size, std::align_val_t alignment) {
    ++test::allocations;
    const auto a = static_cast<std::size_t>(alignment);
    size = size == 0 ? 1 : size;
#ifdef _MSC_VER
    void* ptr = _aligned_malloc(size, a);
#else
    if (size > std::numeric_limits<std::size_t>::max() - (a - 1)) {
        throw std::bad_alloc{};
    }
    void* ptr = std::aligned_alloc(a, (size + a - 1) / a * a);
#endif
    if (ptr != nullptr) {
        return ptr;
    }
    throw std::bad_alloc{};
}

void operator delete(void* ptr, std::align_val_t) noexcept {
#ifdef _MSC_VER
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

void* operator new[](std::size_t size, std::align_val_t a) { return ::operator new(size, a); }
void operator delete[](void* ptr, std::align_val_t a) noexcept { ::operator delete(ptr, a); }
void operator delete(void* ptr, std::size_t, std::align_val_t a) noexcept { ::operator delete(ptr, a); }
void operator delete[](void* ptr, std::size_t, std::align_val_t a) noexcept { ::operator delete(ptr, a); }

int main() {
    using namespace draft_tree;
    const auto initial = test::allocations.load();
    // Exercise the replacement through a function pointer even under optimization.
    void* (*volatile allocate)(std::size_t) = ::operator new;
    ::operator delete(allocate(16));
    CHECK(test::allocations.load() == initial + 1);

    std::array<Token, max_nodes> tokens{};
    std::array<bool, max_nodes * max_nodes> visible{};
    std::array<float, max_nodes * max_nodes> additive{};
    const Token choices[]{1, 2, 3};
    const presets::Head heads[]{choices, choices, choices};
    const presets::Proposal proposals[]{{-1, 0, 1}, {0, 1, 0.8}, {0, 2, 0.2}, {1, 3, 0.9}};
    const auto baseline = test::allocations.load();
    Tree tree;
    for (int repeat = 0; repeat < 100; ++repeat) {
        CHECK(presets::chain(tree, tokens) == Error::none);
        CHECK(tree.expand_mask(visible) == Error::none);
        CHECK(tree.expand_additive_mask(additive) == Error::none);
        CHECK(tree.extract_accepted_path(tokens).count == max_nodes);
        CHECK(presets::binary(tree, tokens) == Error::none);
        CHECK(tree.extract_accepted_path(tokens).count == 7);
        CHECK(presets::medusa(tree, 0, heads) == Error::none);
        CHECK(presets::eagle(tree, proposals, 3) == Error::none);
        CHECK(tree.build({}, {}) == Error::invalid_size);
    }
    CHECK(test::allocations.load() == baseline);
}
