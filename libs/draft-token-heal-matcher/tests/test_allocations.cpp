#include "support.hpp"

#include <array>
#include <limits>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace test {

thread_local std::size_t allocations = 0;

void* allocate(std::size_t size, std::size_t alignment = 0) {
    ++test::allocations;
    if (size == 0) {
        size = 1;
    }
    void* ptr = nullptr;
    if (alignment == 0) {
        ptr = std::malloc(size);
    } else {
#ifdef _WIN32
        ptr = _aligned_malloc(size, alignment);
#else
        if (size > (std::numeric_limits<std::size_t>::max)() - (alignment - 1)) {
            throw std::bad_alloc{};
        }
        const auto rounded = (size + alignment - 1) & ~(alignment - 1);
        ptr = std::aligned_alloc(alignment, rounded);
#endif
    }
    if (!ptr) {
        throw std::bad_alloc{};
    }
    return ptr;
}

void free_aligned(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

} // namespace test

void* operator new(std::size_t n) { return test::allocate(n); }
void* operator new[](std::size_t n) { return test::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    return test::allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return test::allocate(n, static_cast<std::size_t>(a));
}
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::align_val_t) noexcept { test::free_aligned(ptr); }
void operator delete[](void* ptr, std::align_val_t) noexcept { test::free_aligned(ptr); }
void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept { test::free_aligned(ptr); }
void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept { test::free_aligned(ptr); }

int main() {
    const std::string stem(40, 'a');
    const token_heal::Vocabulary vocab({"!", stem, "b", "c", stem + "b", "bc", ""});
    token_heal::SpeculativeHealReconciler matcher(vocab, 256, 128);
    const test::Ids prompt{0, 1};
    const test::Ids draft{2, 3, 2, 3};
    const test::Ids verified{4, 3, 5};
    std::array<token_heal::MaskWord, 1> mask{};
    const auto before = test::allocations;
    for (int i = 0; i < 1000; ++i) {
        test::check(vocab.find_all_extensions(stem).size() == 2);
        vocab.write_prefix_mask(stem, mask);
        const auto plan = matcher.prepare(prompt, 1);
        test::check(plan.mask[0] == mask[0]);
        const auto healed = matcher.heal(prompt, draft, 1);
        test::check(healed && healed->exact_match);
        matcher.write_step_mask(0, mask);
        test::check(token_heal::mask_contains(mask, 4));
        const auto result = matcher.reconcile(prompt, draft, "bcbc", 1);
        test::check(result && result->matched_bytes == 4);
        const auto fixed = matcher.verify(prompt, draft, verified, 1);
        test::check(fixed && fixed->rollback_token == 1);
        test::check(!matcher.reconcile(prompt, draft, "z", 1));
    }
    test::check(test::allocations == before);
}
