#include "check.hpp"
#include "think_loop/loop_guard.hpp"
#include "think_loop/think_budget.hpp"

#include <array>
#include <cstdlib>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace test {

std::size_t allocations{};

void* allocate(std::size_t bytes) {
    ++allocations;
    if (auto* ptr = std::malloc(bytes == 0 ? 1 : bytes)) {
        return ptr;
    }
    throw std::bad_alloc();
}

void* aligned_allocate(std::size_t bytes, std::align_val_t alignment) {
    ++allocations;
    const auto size = static_cast<std::size_t>(alignment);
#ifdef _WIN32
    void* ptr = _aligned_malloc(bytes == 0 ? 1 : bytes, size);
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, size, bytes == 0 ? 1 : bytes) != 0) {
        throw std::bad_alloc();
    }
#endif
    if (ptr == nullptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

void aligned_release(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

} // namespace test

void* operator new(std::size_t n) { return test::allocate(n); }
void* operator new[](std::size_t n) { return test::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return test::aligned_allocate(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return test::aligned_allocate(n, a); }

void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { test::aligned_release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { test::aligned_release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::aligned_release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::aligned_release(p); }

int main() {
    using namespace think_loop;
    const auto before = test::allocations;
    LoopGuard guard;
    constexpr std::array<TokenId, 2> close{1, 2};
    ThinkBudgetController budget(1024, {900, 64}, close);
    const auto baseline = test::allocations;
    CHECK(baseline > before);

    unsigned hits = 0;
    for (unsigned block = 0; block < 32; ++block) {
        guard.reset();
        budget.reset(1024);
        for (unsigned i = 0; i < 1024; ++i) {
            const auto token = budget.next([i](Phase) { return i % 256; });
            CHECK(token);
            if (guard.observe_token(*token, "Check the pressure of this sample.\n")) {
                ++hits;
            }
        }
        CHECK(!guard.finish_text());
        CHECK(!guard.observe_token(1, {}, ContentKind::Structured));
    }
    CHECK(hits != 0);
    CHECK(test::allocations == baseline);
    return 0;
}
